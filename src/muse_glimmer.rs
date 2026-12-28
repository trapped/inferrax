//! Modular Muse-Glimmer-1.5 dense decoder built on the shared `crate::ops` Metal primitives.
//!
//! Supports 3:1 sliding-window RoPE (`window = 2048`, NeoX half-split) + full-attention NoPE,
//! 16:1 GQA with weightless Q/K RMSNorm and `qk_scale_factor` folded into attention scale,
//! gated attention output (`out * sigmoid(gate)`), `CenteredRMSNorm` (`1 + w` pre-added on load),
//! standard final `RMSNorm` (with `output_multiplier` folded into `norm.weight`), logit softcapping,
//! all 6 KV cache formats (`fp16 | int8 | int4 | turbo3 | polar3 | qjl2`), linear & tree speculative
//! verification with DFlash2 hidden-state capture, and prefix-cache snapshots / live cloning.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::linear::{Linear, NativeProjection};
use crate::ops::{
    OpsAttnParams, OpsBatchAttnParams, OpsBatchKvDesc, OpsBatchRowMeta, OpsBuf, OpsBuffer, OpsTape,
    OpsTreeKvLayerItem, OpsTreeKvParams, OpsTreeMeta,
};
use serde_json::Value;

const PREFILL_CHUNK: usize = 512;
const SPLIT_K_PARTS: u32 = 32;

#[derive(Clone, Debug)]
struct MuseGlimmerConfig {
    hidden: usize,
    inter: usize,
    num_layers: usize,
    vocab: usize,
    unpadded_vocab: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    sliding_window: usize,
    eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcap: f32,
    max_pos: usize,
    is_sliding: Vec<bool>,
    rope_theta: Vec<f32>,
}

impl MuseGlimmerConfig {
    fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let req_usize = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("muse_glimmer config missing {k}"))
        };
        let opt_usize = |k: &str, d: usize| -> usize {
            t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize)
        };
        let opt_f32 = |k: &str, d: f32| -> f32 {
            t.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
        };

        let hidden = req_usize("hidden_size")?;
        let inter = req_usize("intermediate_size")?;
        let num_layers = req_usize("num_hidden_layers")?;
        let vocab = req_usize("vocab_size")?;
        let unpadded_vocab = opt_usize("unpadded_vocab_size", vocab).min(vocab);
        let nq = req_usize("num_attention_heads")?;
        let nk = req_usize("num_key_value_heads")?;
        let hd = opt_usize("head_dim", hidden / nq.max(1));
        if nq == 0 || nk == 0 || !nq.is_multiple_of(nk) || hd == 0 || !hd.is_multiple_of(2) || hd > 256 {
            return Err(format!("muse_glimmer unsupported head config nq={nq} nk={nk} hd={hd}"));
        }
        let sliding_window = opt_usize("sliding_window", 2048);
        let default_theta = t
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| t.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500_000.0) as f32;

        let mut is_sliding = Vec::with_capacity(num_layers);
        if let Some(arr) = t.get("layer_types").and_then(Value::as_array) {
            for i in 0..num_layers {
                let s = arr.get(i).and_then(Value::as_str);
                is_sliding.push(match s {
                    Some("sliding_attention") => true,
                    Some("full_attention") => false,
                    _ => i % 4 != 3,
                });
            }
        } else {
            for i in 0..num_layers {
                is_sliding.push(i % 4 != 3);
            }
        }

        let mut rope_theta = Vec::with_capacity(num_layers);
        if let Some(arr) = t.get("layer_rope_theta").and_then(Value::as_array) {
            for i in 0..num_layers {
                let th = arr
                    .get(i)
                    .and_then(Value::as_f64)
                    .map_or(if is_sliding[i] { default_theta } else { 0.0 }, |v| v as f32);
                rope_theta.push(th);
            }
        } else {
            for &sl in &is_sliding {
                rope_theta.push(if sl { default_theta } else { 0.0 });
            }
        }

        Ok(Self {
            hidden,
            inter,
            num_layers,
            vocab,
            unpadded_vocab,
            nq,
            nk,
            hd,
            sliding_window,
            eps: opt_f32("rms_norm_eps", 1e-5),
            post_norm_eps: opt_f32("post_norm_eps", 1e-8),
            qk_scale_factor: opt_f32("qk_scale_factor", 3.87),
            output_multiplier: opt_f32("output_multiplier", 0.196_116_14),
            final_logit_softcap: opt_f32("final_logit_softcapping", 20.0),
            max_pos: opt_usize("max_position_embeddings", 1_048_576),
            is_sliding,
            rope_theta,
        })
    }
}

fn kv_slot_bytes(nk: usize, hd: usize, kv_mode: u32) -> (usize, usize, usize, usize) {
    match kv_mode {
        5 => (nk * (hd / 32) * 12, nk * (hd / 32) * 8, nk * 4, nk * 2),
        3 | 4 => (nk * (hd / 32) * 12, nk * (hd / 32) * 12, nk * 2, nk * 2),
        2 => (nk * (hd / 2), nk * (hd / 2), nk * (hd / 32) * 4, nk * (hd / 32) * 4),
        1 => (nk * hd, nk * hd, nk * 2, nk * 2),
        _ => (nk * hd * 2, nk * hd * 2, 0, 0),
    }
}

struct LayerWeights {
    sliding: usize,
    rope_theta: f32,
    input_norm: OpsBuffer,
    post_attn_norm: OpsBuffer,
    pre_ffn_norm: OpsBuffer,
    post_ffn_norm: OpsBuffer,
    q_proj: NativeProjection,
    k_proj: NativeProjection,
    v_proj: NativeProjection,
    gate_proj: NativeProjection,
    o_proj: NativeProjection,
    mlp_gate: NativeProjection,
    mlp_up: NativeProjection,
    mlp_down: NativeProjection,
}

struct LayerCache {
    is_sliding: bool,
    nk: usize,
    hd: usize,
    kv_mode: u32,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
    k_scales: Option<OpsBuffer>,
    v_scales: Option<OpsBuffer>,
}

impl LayerCache {
    fn new(gpu: &Linear, nk: usize, hd: usize, sliding: usize, kv_mode: u32) -> Result<Self, String> {
        if kv_mode >= 2 && !hd.is_multiple_of(32) {
            return Err(format!("muse_glimmer: quantized KV mode {kv_mode} requires head_dim % 32 == 0, got {hd}"));
        }
        let is_sliding = sliding > 0;
        let kv_cap = if is_sliding {
            (sliding + PREFILL_CHUNK).next_power_of_two()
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

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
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

    fn raw_ptrs(&self, out: &mut Vec<*mut std::ffi::c_void>) {
        out.push(self.k_cache.raw());
        out.push(self.v_cache.raw());
        if let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales) {
            out.push(ks.raw());
            out.push(vs.raw());
        }
    }
}

struct Scratch {
    cap: usize,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    attn_q: OpsBuffer,
    attn_k: OpsBuffer,
    attn_v: OpsBuffer,
    attn_gate: OpsBuffer,
    attn_out: OpsBuffer,
    attn_proj_out: OpsBuffer,
    mlp_in: OpsBuffer,
    mlp_gate_out: OpsBuffer,
    mlp_up_out: OpsBuffer,
    mlp_out: OpsBuffer,
    part_splits: usize,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    tree_meta: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
}

impl Scratch {
    fn new(gpu: &Linear, cfg: &MuseGlimmerConfig, cap: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.hd;
        let kv_dim = cfg.nk * cfg.hd;
        let max_dim = cfg.inter.max(h).max(q_dim);
        let n_tiles = cfg.unpadded_vocab.div_ceil(512);
        let part_splits = 64usize;
        Ok(Self {
            cap,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_norm: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_h: OpsBuffer::new(gpu, cap.max(48) * max_dim * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap.max(48) * (max_dim / 64).max(1) * 4, false)?,
            attn_q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_proj_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_gate_out: OpsBuffer::new(gpu, cap * cfg.inter * 4, false)?,
            mlp_up_out: OpsBuffer::new(gpu, cap * cfg.inter * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            part_splits,
            part_ml: OpsBuffer::new(gpu, 16 * cfg.nq * part_splits * 8, false)?,
            part_o: OpsBuffer::new(gpu, 16 * cfg.nq * part_splits * cfg.hd * 4, false)?,
            tree_meta: OpsBuffer::new(gpu, std::mem::size_of::<OpsTreeMeta>().max(256), true)?,
            logits: OpsBuffer::new(gpu, cfg.vocab.max(h) * 4, true)?,
            win_ids: OpsBuffer::new(gpu, cap.max(16) * n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, cap.max(16) * n_tiles * 4, true)?,
        })
    }

    fn ensure_part_splits(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_splits: usize) -> Result<(), String> {
        if need_splits <= self.part_splits {
            return Ok(());
        }
        let next = need_splits.next_power_of_two().min(128);
        self.part_ml = OpsBuffer::new(gpu, 16 * cfg.nq * next * 8, false)?;
        self.part_o = OpsBuffer::new(gpu, 16 * cfg.nq * next * cfg.hd * 4, false)?;
        self.part_splits = next;
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct PendingTreeAccept {
    base_pos: usize,
    path: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool },
    VerifyAll,
}

pub(crate) struct MuseGlimmerPromptSnap {
    pub(crate) pos: usize,
    kv_caps: Vec<usize>,
    bufs: crate::linear::BufferSnapshot,
}

pub(crate) struct MuseGlimmer {
    cfg: MuseGlimmerConfig,
    kv_mode: u32,
    limit: usize,
    embed_name: String,
    final_norm: OpsBuffer,
    lm_head: NativeProjection,
    layers: Vec<LayerWeights>,
    caches: Vec<LayerCache>,
    scratch: Scratch,
    pending_tree_accept: Option<PendingTreeAccept>,
    taps: Option<OpsBuffer>,
    taps_count: usize,
    tree_kv_tbl: OpsBuffer,
    tree_kv_dirty: bool,
    batch_row_meta: OpsBuffer,
    batch_kv_desc: OpsBuffer,
    tape: OpsTape,
    emb_scratch: Vec<f32>,
}

fn upload_f32_slice(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn upload_centered_norm(c: &Checkpoint, gpu: &Linear, name: &str) -> Result<OpsBuffer, String> {
    let mut vals = c.values(name)?;
    for v in &mut vals {
        *v += 1.0;
    }
    upload_f32_slice(gpu, &vals)
}

fn resolve_prefixes(c: &Checkpoint) -> (String, String) {
    let model_prefix = if c.has("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else if c.has("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    };
    let head = if c.has("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else if c.has("lm_head.weight") {
        "lm_head"
    } else {
        "language_model.model.embed_tokens"
    };
    (model_prefix.to_owned(), head.to_owned())
}

fn kv_mode_id(mode: KvCacheMode) -> u32 {
    match mode {
        KvCacheMode::Fp32 | KvCacheMode::Fp16 => 0,
        KvCacheMode::Int8 => 1,
        KvCacheMode::Int4 => 2,
        KvCacheMode::Turbo3 => 3,
        KvCacheMode::Polar3 => 4,
        KvCacheMode::Qjl2 => 5,
    }
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let kv_mode = kv_mode_id(c.kv_cache());
        let (model_prefix, head_name) = resolve_prefixes(c);
        let embed_name = format!("{model_prefix}.embed_tokens");

        let load_proj = |name: &str| -> Result<NativeProjection, String> {
            let m = c.projection_matrix(name, None)?;
            NativeProjection::matrix(&m)
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut caches = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("{model_prefix}.layers.{i}");
            let is_sliding = cfg.is_sliding[i];
            let sliding = if is_sliding { cfg.sliding_window } else { 0 };
            let input_norm = upload_centered_norm(c, gpu, &format!("{p}.input_layernorm.weight"))?;
            let post_attn_norm = upload_centered_norm(c, gpu, &format!("{p}.post_attention_layernorm.weight"))?;
            let pre_ffn_norm = upload_centered_norm(c, gpu, &format!("{p}.pre_feedforward_layernorm.weight"))?;
            let post_ffn_norm = upload_centered_norm(c, gpu, &format!("{p}.post_feedforward_layernorm.weight"))?;
            let q_proj = load_proj(&format!("{p}.self_attn.q_proj"))?;
            let k_proj = load_proj(&format!("{p}.self_attn.k_proj"))?;
            let v_proj = load_proj(&format!("{p}.self_attn.v_proj"))?;
            let gate_proj = load_proj(&format!("{p}.self_attn.gate_proj"))?;
            let o_proj = load_proj(&format!("{p}.self_attn.o_proj"))?;
            let mlp_gate = load_proj(&format!("{p}.mlp.gate_proj"))?;
            let mlp_up = load_proj(&format!("{p}.mlp.up_proj"))?;
            let mlp_down = load_proj(&format!("{p}.mlp.down_proj"))?;

            layers.push(LayerWeights {
                sliding,
                rope_theta: cfg.rope_theta[i],
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                q_proj,
                k_proj,
                v_proj,
                gate_proj,
                o_proj,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
            caches.push(LayerCache::new(gpu, cfg.nk, cfg.hd, sliding, kv_mode)?);
        }

        // Standard final RMSNorm (NOT centered 1 + w) with output_multiplier folded once on load.
        let mut final_norm_vals = c.values(&format!("{model_prefix}.norm.weight"))?;
        for v in &mut final_norm_vals {
            *v *= cfg.output_multiplier;
        }
        let final_norm = upload_f32_slice(gpu, &final_norm_vals)?;
        let lm_head = load_proj(&head_name)?;
        let scratch = Scratch::new(gpu, &cfg, PREFILL_CHUNK)?;
        let tree_kv_tbl = OpsBuffer::new(
            gpu,
            cfg.num_layers * std::mem::size_of::<OpsTreeKvLayerItem>(),
            true,
        )?;
        let batch_row_meta = OpsBuffer::new(
            gpu,
            64 * std::mem::size_of::<OpsBatchRowMeta>(),
            true,
        )?;
        let batch_kv_desc = OpsBuffer::new(
            gpu,
            cfg.num_layers * 64 * std::mem::size_of::<OpsBatchKvDesc>(),
            true,
        )?;
        let limit = cfg.max_pos;

        Ok(Self {
            cfg,
            kv_mode,
            limit,
            embed_name,
            final_norm,
            lm_head,
            layers,
            caches,
            scratch,
            pending_tree_accept: None,
            taps: None,
            taps_count: 0,
            tree_kv_tbl,
            tree_kv_dirty: true,
            batch_row_meta,
            batch_kv_desc,
            tape: OpsTape::default(),
            emb_scratch: Vec::new(),
        })
    }

    pub(crate) fn can_verify(&self) -> bool {
        true
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn set_context_limit(&mut self, max_len: usize) {
        self.limit = max_len.clamp(1, self.cfg.max_pos);
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    fn ensure_scratch(&mut self, gpu: &Linear, count: usize) -> Result<(), String> {
        if count > self.scratch.cap {
            let new_cap = count.next_power_of_two();
            self.scratch = Scratch::new(gpu, &self.cfg, new_cap)?;
            if self.taps.is_some() && self.taps_count > 0 {
                self.taps = Some(OpsBuffer::new(
                    gpu,
                    self.taps_count * new_cap * self.cfg.hidden * 4,
                    true,
                )?);
            }
        }
        Ok(())
    }

    fn ensure_batch_meta(
        &mut self,
        gpu: &Linear,
        total_rows: usize,
        num_layers: usize,
        n_seq: usize,
    ) -> Result<(), String> {
        let need_rows = total_rows * std::mem::size_of::<OpsBatchRowMeta>();
        if need_rows > self.batch_row_meta.bytes() {
            self.batch_row_meta = OpsBuffer::new(gpu, need_rows.next_power_of_two(), true)?;
        }
        let need_kv = num_layers * n_seq * std::mem::size_of::<OpsBatchKvDesc>();
        if need_kv > self.batch_kv_desc.bytes() {
            self.batch_kv_desc = OpsBuffer::new(gpu, need_kv.next_power_of_two(), true)?;
        }
        Ok(())
    }

    fn ensure_external_taps(&mut self, gpu: &Linear, n_taps: usize) -> Result<(), String> {
        let need_bytes = n_taps * self.scratch.cap * self.cfg.hidden * 4;
        if self.taps.is_none() || self.taps_count < n_taps {
            self.taps = Some(OpsBuffer::new(gpu, need_bytes, true)?);
            self.taps_count = n_taps;
        }
        Ok(())
    }

    fn sync_tree_kv_tbl(&mut self) {
        if !self.tree_kv_dirty {
            return;
        }
        let items = self.tree_kv_tbl.as_mut_slice::<OpsTreeKvLayerItem>(self.caches.len());
        for (it, vc) in items.iter_mut().zip(&self.caches) {
            *it = OpsTreeKvLayerItem {
                k_addr: vc.k_cache.gpu_address(),
                v_addr: vc.v_cache.gpu_address(),
                ks_addr: vc.k_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                vs_addr: vc.v_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                nk: vc.nk as u32,
                head_dim: vc.hd as u32,
                kv_cap: vc.kv_cap as u32,
                sliding: u32::from(vc.is_sliding),
            };
        }
        self.tree_kv_dirty = false;
    }

    fn encode_tree_accept(&mut self, acc: &PendingTreeAccept) {
        self.sync_tree_kv_tbl();
        let mut path_arr = [0u8; 16];
        for (j, &p) in acc.path.iter().enumerate().take(16) {
            path_arr[j] = p;
        }
        let mut res: Vec<OpsBuf> = Vec::with_capacity(self.caches.len() * 4);
        for vc in &self.caches {
            res.push(vc.k_cache.as_buf());
            res.push(vc.v_cache.as_buf());
            if let Some(ks) = &vc.k_scales {
                res.push(ks.as_buf());
            }
            if let Some(vs) = &vc.v_scales {
                res.push(vs.as_buf());
            }
        }
        let p = OpsTreeKvParams {
            base_pos: acc.base_pos as u32,
            keep: acc.path.len() as u32,
            nk: self.cfg.nk as u32,
            head_dim: 0,
            kv_cap: 0,
            sliding: 0,
            kv_int8: self.kv_mode,
            pad0: self.caches.len() as u32,
            path: path_arr,
        };
        self.tape.tree_accept_kv_batch(
            self.tree_kv_tbl.as_buf(),
            self.caches.len(),
            self.cfg.nk,
            p,
            &res,
        );
    }

    fn flush_pending_tree_accept(&mut self, gpu: &Linear) -> Result<(), String> {
        let Some(acc) = self.pending_tree_accept.take() else {
            return Ok(());
        };
        self.tape.clear();
        self.encode_tree_accept(&acc);
        self.tape.execute(gpu, &[])?;
        self.tape.clear();
        Ok(())
    }

    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("muse_glimmer: empty token slice".into());
        }
        if pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer: position {} exceeds context limit {}",
                pos + tokens.len(),
                self.limit
            ));
        }
        let mut cur_pos = pos;
        let mut off = 0usize;
        while off < tokens.len() {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let take = (tokens.len() - off).min(PREFILL_CHUNK);
            let _ = self.forward_chunk(c, &tokens[off..off + take], cur_pos, ChunkMode::Advance, None, None, 0)?;
            cur_pos += take;
            off += take;
        }
        Ok(())
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
        need_logits: bool,
    ) -> Result<(Vec<f32>, u32), String> {
        let (logits, tok, _) =
            self.forward_tokens_capturing(c, tokens, pos, need_logits, true, None)?;
        Ok((logits, tok.unwrap_or(0)))
    }

    pub(crate) fn forward_tokens_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
        need_logits: bool,
        emit: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Option<u32>, Vec<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("muse_glimmer: empty token slice".into());
        }
        if pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer: position {} exceeds context limit {}",
                pos + tokens.len(),
                self.limit
            ));
        }
        let mut last_logits = Vec::new();
        let mut last_tok = None;
        let mut captured_all = Vec::new();
        let mut cur_pos = pos;
        let total = tokens.len();
        let cap_keep_from = total.saturating_sub(2048);
        let mut off = 0usize;
        while off < total {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let take = (total - off).min(PREFILL_CHUNK);
            let is_last = off + take == total;
            let mode = if is_last && emit {
                ChunkMode::EmitLast { need_logits }
            } else {
                ChunkMode::Advance
            };
            let chunk_cap = capture_layers.filter(|_| off + take > cap_keep_from);
            let cap_skip = if chunk_cap.is_some() { cap_keep_from.saturating_sub(off) } else { 0 };
            let (lg, ids, cap) =
                self.forward_chunk(c, &tokens[off..off + take], cur_pos, mode, chunk_cap, None, cap_skip)?;
            if chunk_cap.is_some() {
                captured_all.extend(cap);
            }
            if is_last && emit {
                last_logits = lg;
                last_tok = ids.first().copied();
            }
            cur_pos += take;
            off += take;
        }
        Ok((last_logits, last_tok, captured_all))
    }

    pub(crate) fn verify_greedy_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.is_empty() || tokens.len() > 16 {
            return Err(format!("muse_glimmer verify window {} out of 1..=16", tokens.len()));
        }
        if tokens.len() == 1 {
            let (_, ids, captured) = self.forward_chunk(
                c,
                tokens,
                start,
                ChunkMode::EmitLast { need_logits: false },
                capture_layers,
                None,
                0,
            )?;
            return Ok((ids, 0, captured));
        }
        let (_, target_ids, mut captured) =
            self.forward_chunk(c, tokens, start, ChunkMode::VerifyAll, capture_layers, None, 0)?;
        let accepted = target_ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        if capture_layers.is_some() {
            captured.truncate(keep);
        }
        // No recurrent/conv state: accepted KV slots [start..start+keep] are already exact.
        Ok((target_ids[..keep].to_vec(), 0, captured))
    }

    pub(crate) fn verify_tree_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        parents: &[i8],
        start: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        let n = tokens.len();
        if n != parents.len() || !(2..=16).contains(&n) || parents[0] != -1 {
            return Err(format!("muse_glimmer invalid tree verify window len={n}"));
        }
        let mut meta = OpsTreeMeta {
            tree_mode: 1,
            parents: [-1i8; 16],
            depths: [0u8; 16],
            anc_mask: [0u16; 16],
        };
        meta.anc_mask[0] = 1u16;
        for i in 1..n {
            let p = parents[i];
            if p < 0 || (p as usize) >= i {
                return Err(format!("muse_glimmer invalid tree parent {p} at node {i}"));
            }
            meta.parents[i] = p;
            meta.depths[i] = meta.depths[p as usize] + 1;
            meta.anc_mask[i] = meta.anc_mask[p as usize] | (1u16 << i);
        }
        self.scratch.tree_meta.as_mut_slice::<OpsTreeMeta>(1)[0] = meta;
        let tree_buf = self.scratch.tree_meta.as_buf();
        let (_, target_ids, mut captured) = self.forward_chunk(
            c,
            tokens,
            start,
            ChunkMode::VerifyAll,
            capture_layers,
            Some(tree_buf),
            0,
        )?;
        let mut path: Vec<u8> = Vec::with_capacity(n);
        let mut emitted: Vec<u32> = Vec::with_capacity(n);
        let mut cur = 0usize;
        path.push(0);
        loop {
            let pred = target_ids[cur];
            emitted.push(pred);
            if let Some(child) =
                (cur + 1..n).find(|&j| parents[j] as usize == cur && tokens[j] == pred)
            {
                path.push(child as u8);
                cur = child;
            } else {
                break;
            }
        }
        let path_captured = if capture_layers.is_some() && captured.len() == n {
            path.iter()
                .map(|&idx| std::mem::take(&mut captured[idx as usize]))
                .collect()
        } else {
            Vec::new()
        };
        let need_kv_compact = path.iter().enumerate().any(|(j, &p)| p as usize != j);
        if need_kv_compact {
            self.pending_tree_accept = Some(PendingTreeAccept {
                base_pos: start,
                path,
            });
        }
        Ok((emitted, 0, path_captured))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
        external_taps: Option<&[usize]>,
        tree_meta: Option<OpsBuf>,
        capture_skip: usize,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        let gpu = c.gpu()?;
        let count = tokens.len();
        let h = self.cfg.hidden;
        let inter = self.cfg.inter;
        let nq = self.cfg.nq;
        let nk = self.cfg.nk;
        let hd = self.cfg.hd;
        let q_dim = nq * hd;
        let eps = self.cfg.eps;
        let post_eps = self.cfg.post_norm_eps;
        let use_nax = count > 16;
        let verify_mode = mode == ChunkMode::VerifyAll;
        let attn_scale = self.cfg.qk_scale_factor / (hd as f32).sqrt();
        let block_bytes = count * h * 4;

        self.ensure_scratch(gpu, count)?;
        if count <= 16 {
            let k_hi = base_pos + count;
            let mut need_splits = if k_hi <= 256 {
                k_hi.div_ceil(64)
            } else if k_hi <= 8192 {
                4 + (k_hi - 256).div_ceil(256)
            } else if k_hi <= 32768 {
                35 + (k_hi - 8192).div_ceil(512)
            } else {
                83 + (k_hi - 32768).div_ceil(1024)
            };
            if self.cfg.sliding_window > 0 {
                need_splits = need_splits.max(self.cfg.sliding_window.div_ceil(128) + 2);
            }
            self.scratch.ensure_part_splits(gpu, &self.cfg, need_splits.max(1))?;
        }
        for vc in &mut self.caches {
            let old_cap = vc.kv_cap;
            vc.ensure_cap(gpu, base_pos + count, base_pos)?;
            if vc.kv_cap != old_cap {
                self.tree_kv_dirty = true;
            }
        }
        let tap_ids: Vec<usize> = external_taps.map_or_else(Vec::new, |e| e.to_vec());
        if !tap_ids.is_empty() {
            self.ensure_external_taps(gpu, tap_ids.len())?;
        }
        let taps_buf_opt = if !tap_ids.is_empty() {
            Some(self.taps.as_ref().unwrap().as_buf())
        } else {
            None
        };

        // Embed tokens into shared `x_cur`.
        self.emb_scratch.clear();
        self.emb_scratch.reserve(count * h);
        for &tok in tokens {
            c.row_into(&self.embed_name, tok as usize, &mut self.emb_scratch)?;
        }
        self.scratch
            .x_cur
            .as_mut_slice::<f32>(count * h)
            .copy_from_slice(&self.emb_scratch);

        self.tape.clear();
        if let Some(acc) = self.pending_tree_accept.take() {
            self.encode_tree_accept(&acc);
        }

        let x_cur = self.scratch.x_cur.as_buf();
        let x_norm = self.scratch.x_norm.as_buf();
        let xh = self.scratch.x_h.as_buf();
        let xs = self.scratch.x_sum.as_buf();
        let attn_q = self.scratch.attn_q.as_buf();
        let attn_k = self.scratch.attn_k.as_buf();
        let attn_v = self.scratch.attn_v.as_buf();
        let attn_gate = self.scratch.attn_gate.as_buf();
        let attn_out = self.scratch.attn_out.as_buf();
        let attn_proj_out = self.scratch.attn_proj_out.as_buf();
        let mlp_in = self.scratch.mlp_in.as_buf();
        let mlp_gate_out = self.scratch.mlp_gate_out.as_buf();
        let mlp_up_out = self.scratch.mlp_up_out.as_buf();
        let mlp_out = self.scratch.mlp_out.as_buf();
        let part_ml = self.scratch.part_ml.as_buf();
        let part_o = self.scratch.part_o.as_buf();

        // 1) Weightless input embedding RMSNorm + layer 0 pre-attention CenteredRMSNorm.
        self.tape.rms_norm(x_cur, None, None, x_cur, count, h, eps, 0.0);
        if let Some(first_layer) = self.layers.first() {
            self.tape.rms_norm(x_cur, None, Some(first_layer.input_norm.as_buf()), x_norm, count, h, eps, 0.0);
        }

        for (li, layer) in self.layers.iter().enumerate() {
            let vc = &self.caches[li];

            if use_nax {
                self.tape.prep_half_sum(x_norm, xh, xs, count, h);
            }
            self.tape.project_multi(
                &[
                    (layer.q_proj, attn_q),
                    (layer.k_proj, attn_k),
                    (layer.v_proj, attn_v),
                    (layer.gate_proj, attn_gate),
                ],
                x_norm,
                xh,
                xs,
                count,
                use_nax,
            );

            // Weightless Q/K RMSNorm + NeoX half-split RoPE (sliding) or NoPE (full).
            self.tape.qk_norm_rope_ex(
                attn_q,
                None,
                true,
                tree_meta,
                count,
                nq,
                hd,
                base_pos,
                eps,
                layer.rope_theta,
            );
            self.tape.qk_norm_rope_ex(
                attn_k,
                None,
                true,
                tree_meta,
                count,
                nk,
                hd,
                base_pos,
                eps,
                layer.rope_theta,
            );

            let attn_p = OpsAttnParams {
                count: count as u32,
                base_pos: base_pos as u32,
                nq: nq as u32,
                nk: nk as u32,
                head_dim: hd as u32,
                kv_cap: vc.kv_cap as u32,
                sliding: layer.sliding as u32,
                d_rel: 0,
                rel_extent: 0,
                has_sink: 0,
                has_gate: 1,
                kv_int8: self.kv_mode,
                scale: attn_scale,
                splits: SPLIT_K_PARTS,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };

            self.tape.kv_write(
                attn_k,
                attn_v,
                vc.k_cache.as_buf(),
                vc.v_cache.as_buf(),
                vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                attn_p,
            );

            let fused_attn_xh = !use_nax && count <= 16;
            self.tape.attn_flash_tree_with_xh(
                attn_q,
                vc.k_cache.as_buf(),
                vc.v_cache.as_buf(),
                vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                None,
                None,
                None,
                Some(attn_gate),
                attn_out,
                if fused_attn_xh { Some(xh) } else { None },
                Some(part_ml),
                Some(part_o),
                tree_meta,
                attn_p,
            );

            if use_nax {
                self.tape.prep_half_sum(attn_out, xh, xs, count, q_dim);
            }
            self.tape.project_with_prepped_xh(
                layer.o_proj,
                attn_out,
                xh,
                xs,
                attn_proj_out,
                count,
                use_nax,
                fused_attn_xh,
            );

            // Fused post-attention CenteredRMSNorm + residual add + pre-feedforward CenteredRMSNorm.
            self.tape.norm_resid_norm(
                attn_proj_out,
                x_cur,
                layer.post_attn_norm.as_buf(),
                Some(layer.pre_ffn_norm.as_buf()),
                Some(mlp_in),
                count,
                h,
                post_eps,
                eps,
            );
            if use_nax {
                self.tape.prep_half_sum(mlp_in, xh, xs, count, h);
            }
            self.tape.project_multi(
                &[
                    (layer.mlp_gate, mlp_gate_out),
                    (layer.mlp_up, mlp_up_out),
                ],
                mlp_in,
                xh,
                xs,
                count,
                use_nax,
            );
            self.tape.swiglu_mul(mlp_gate_out, mlp_up_out, mlp_gate_out, count * inter);
            if use_nax {
                self.tape.prep_half_sum(mlp_gate_out, xh, xs, count, inter);
            }
            self.tape.project(layer.mlp_down, mlp_gate_out, xh, xs, mlp_out, count, use_nax);

            // Fused post-feedforward CenteredRMSNorm + residual add + next layer pre-attention CenteredRMSNorm.
            let next_input_norm = self.layers.get(li + 1).map(|nl| nl.input_norm.as_buf());
            self.tape.norm_resid_norm(
                mlp_out,
                x_cur,
                layer.post_ffn_norm.as_buf(),
                next_input_norm,
                next_input_norm.map(|_| x_norm),
                count,
                h,
                post_eps,
                eps,
            );

            // Optional DFlash2 hidden capture AFTER layer `li`.
            if let Some(taps_buf) = taps_buf_opt {
                for (ti, &tid) in tap_ids.iter().enumerate() {
                    if tid == li {
                        self.tape.copy_buf(x_cur, taps_buf.at(ti * block_bytes), block_bytes);
                    }
                }
            }
        }

        let n_tiles = self.cfg.unpadded_vocab.div_ceil(512);
        match mode {
            ChunkMode::Advance => {}
            ChunkMode::VerifyAll => {
                self.tape.rms_norm(
                    x_cur,
                    None,
                    Some(self.final_norm.as_buf()),
                    x_norm,
                    count,
                    h,
                    eps,
                    0.0,
                );
                self.tape.lm_head_batch(
                    self.lm_head,
                    x_norm,
                    xh,
                    xs,
                    Some(self.scratch.win_ids.as_buf()),
                    Some(self.scratch.win_vals.as_buf()),
                    None,
                    self.scratch.logits.as_buf(),
                    count,
                    h,
                    self.cfg.vocab,
                    self.cfg.unpadded_vocab,
                    false,
                    self.cfg.final_logit_softcap,
                    n_tiles,
                );
            }
            ChunkMode::EmitLast { need_logits } => {
                let last_off = (count - 1) * h * 4;
                self.tape.rms_norm(
                    x_cur.at(last_off),
                    None,
                    Some(self.final_norm.as_buf()),
                    x_norm,
                    1,
                    h,
                    eps,
                    0.0,
                );
                if need_logits {
                    self.tape.project(
                        self.lm_head,
                        x_norm,
                        OpsBuf::NULL,
                        OpsBuf::NULL,
                        self.scratch.logits.as_buf(),
                        1,
                        false,
                    );
                    self.tape.logit_softcap_greedy(
                        self.scratch.logits.as_buf(),
                        self.scratch.win_ids.as_buf(),
                        self.scratch.win_vals.as_buf(),
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        self.cfg.final_logit_softcap,
                    );
                } else {
                    self.tape.lm_head_greedy(
                        self.lm_head,
                        x_norm,
                        self.scratch.win_ids.as_buf(),
                        self.scratch.win_vals.as_buf(),
                        self.scratch.logits.as_buf(),
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        self.cfg.final_logit_softcap,
                    );
                }
            }
        }

        self.tape.execute(gpu, &[])?;
        self.tape.clear();

        let mut captured = Vec::new();
        if !tap_ids.is_empty() && capture_skip < count {
            let n_taps = tap_ids.len();
            let taps_sl = self.taps.as_ref().unwrap().as_slice::<f32>(n_taps * count * h);
            captured.reserve(count - capture_skip);
            for row in capture_skip..count {
                let mut cat = Vec::with_capacity(n_taps * h);
                for ti in 0..n_taps {
                    let off = (ti * count + row) * h;
                    cat.extend_from_slice(&taps_sl[off..off + h]);
                }
                captured.push(cat);
            }
        }

        if mode == ChunkMode::Advance {
            return Ok((Vec::new(), Vec::new(), captured));
        }

        let n_rows = if verify_mode { count } else { 1 };
        let wids = self.scratch.win_ids.as_slice::<u32>(n_rows * n_tiles);
        let wvals = self.scratch.win_vals.as_slice::<f32>(n_rows * n_tiles);
        let mut winners = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            let r_off = row * n_tiles;
            for (&id, &v) in wids[r_off..r_off + n_tiles]
                .iter()
                .zip(wvals[r_off..r_off + n_tiles].iter())
            {
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            winners.push(best_i);
        }
        let logits = if matches!(mode, ChunkMode::EmitLast { need_logits: true }) {
            self.scratch.logits.as_slice::<f32>(self.cfg.unpadded_vocab).to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, winners, captured))
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<MuseGlimmerPromptSnap> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut ptrs = Vec::with_capacity(self.caches.len() * 4);
        let mut kv_caps = Vec::with_capacity(self.caches.len());
        for vc in &self.caches {
            kv_caps.push(vc.kv_cap);
            vc.raw_ptrs(&mut ptrs);
        }
        let bufs = gpu.clone_buffers(&ptrs)?;
        Some(MuseGlimmerPromptSnap { pos, kv_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &MuseGlimmerPromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        self.pending_tree_accept = None;
        if snap.kv_caps.len() != self.caches.len() {
            return false;
        }
        for (vc, &cap) in self.caches.iter_mut().zip(&snap.kv_caps) {
            if vc.kv_cap != cap {
                let old_cap = vc.kv_cap;
                if vc.ensure_cap(gpu, cap, 0).is_err() || vc.kv_cap != cap {
                    return false;
                }
                if vc.kv_cap != old_cap {
                    self.tree_kv_dirty = true;
                }
            }
        }
        let mut ptrs = Vec::with_capacity(self.caches.len() * 4);
        for vc in &self.caches {
            vc.raw_ptrs(&mut ptrs);
        }
        gpu.restore_buffers(&snap.bufs, &ptrs)
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.set_context_limit(self.limit);
        for (dst, src) in cloned.caches.iter_mut().zip(&self.caches) {
            if dst.kv_cap < src.kv_cap && dst.ensure_cap(gpu, src.kv_cap, 0).is_err() {
                return None;
            }
        }
        let mut src_ptrs = Vec::with_capacity(self.caches.len() * 4);
        let mut dst_ptrs = Vec::with_capacity(self.caches.len() * 4);
        for vc in &self.caches {
            vc.raw_ptrs(&mut src_ptrs);
        }
        for vc in &cloned.caches {
            vc.raw_ptrs(&mut dst_ptrs);
        }
        let snap = gpu.clone_buffers(&src_ptrs)?;
        if !gpu.restore_buffers(&snap, &dst_ptrs) {
            return None;
        }
        Some(cloned)
    }

    /// True multi-stream batched forward pass for `MuseGlimmer`: concatenates all
    /// sequences' tokens along `M` so every linear projection (`Q/K/V/Gate`, `O`,
    /// `MLP Gate/Up/Down`, `lm_head`) reads weights ONCE across the entire batch in
    /// ONE Metal tape submission, while keeping each sequence's KV cache & RoPE exact.
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_batch_capturing(
        c: &Checkpoint,
        rows: &mut [(&mut Self, &[u32], usize, bool)],
        verify_all: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<Vec<(Vec<u32>, Vec<Vec<f32>>)>, String> {
        let Some((first_row, rest_rows)) = rows.split_first_mut() else {
            return Ok(Vec::new());
        };
        let gpu = c.gpu()?;
        let n_seq = 1 + rest_rows.len();
        let mut spans: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(n_seq);
        let mut total_rows = 0usize;
        let mut max_kv_end = 0usize;
        let limit = first_row.0.limit;
        let num_layers = first_row.0.cfg.num_layers;

        // Validate shapes, flush any pending tree KV compacts, and grow per-sequence KV caches.
        {
            if first_row.1.is_empty() || first_row.2 + first_row.1.len() > limit {
                return Err("muse_glimmer batch: sequence 0 empty or exceeds context limit".into());
            }
            first_row.0.flush_pending_tree_accept(gpu)?;
            let end0 = first_row.2 + first_row.1.len();
            for vc in &mut first_row.0.caches {
                let old_cap = vc.kv_cap;
                vc.ensure_cap(gpu, end0, first_row.2)?;
                if vc.kv_cap != old_cap {
                    first_row.0.tree_kv_dirty = true;
                }
            }
            spans.push((0, first_row.1.len(), first_row.2, first_row.3));
            total_rows += first_row.1.len();
            max_kv_end = max_kv_end.max(end0);
        }
        for (si, (seq, toks, start, emit)) in rest_rows.iter_mut().enumerate() {
            if toks.is_empty() || *start + toks.len() > limit {
                return Err(format!(
                    "muse_glimmer batch: sequence {} empty or exceeds context limit",
                    si + 1
                ));
            }
            seq.flush_pending_tree_accept(gpu)?;
            let end_s = *start + toks.len();
            for vc in &mut seq.caches {
                let old_cap = vc.kv_cap;
                vc.ensure_cap(gpu, end_s, *start)?;
                if vc.kv_cap != old_cap {
                    seq.tree_kv_dirty = true;
                }
            }
            spans.push((total_rows, toks.len(), *start, *emit));
            total_rows += toks.len();
            max_kv_end = max_kv_end.max(end_s);
        }

        let first = &mut *first_row.0;
        let h = first.cfg.hidden;
        let inter = first.cfg.inter;
        let nq = first.cfg.nq;
        let nk = first.cfg.nk;
        let hd = first.cfg.hd;
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let eps = first.cfg.eps;
        let post_eps = first.cfg.post_norm_eps;
        let attn_scale = (hd as f32).powf(-0.5) * first.cfg.qk_scale_factor;
        let use_nax = total_rows > 16;
        let block_bytes = total_rows * h * 4;

        let need_splits = max_kv_end.div_ceil(128).clamp(SPLIT_K_PARTS as usize, 128);
        first.scratch.ensure_part_splits(gpu, &first.cfg, need_splits)?;
        first.ensure_scratch(gpu, total_rows)?;
        let use_batch_attn = n_seq >= 2
            && (nq % nk) == 0
            && hd <= 128
            && (hd & 3) == 0
            && (total_rows >= 8 || max_kv_end <= 2048);
        let mut kv_res_buf: Vec<OpsBuf> = Vec::new();
        if use_batch_attn {
            first.ensure_batch_meta(gpu, total_rows, num_layers, n_seq)?;
            {
                let rm = first.batch_row_meta.as_mut_slice::<OpsBatchRowMeta>(total_rows);
                for (si, &(r_off, r_len, base_pos, _)) in spans.iter().enumerate() {
                    for dt in 0..r_len {
                        let pos = (base_pos + dt) as u32;
                        rm[r_off + dt] = OpsBatchRowMeta {
                            seq_idx: si as u32,
                            pos,
                            k_lo: 0,
                            k_hi: pos + 1,
                        };
                    }
                }
            }
            {
                let kd = first.batch_kv_desc.as_mut_slice::<OpsBatchKvDesc>(num_layers * n_seq);
                for li in 0..num_layers {
                    for si in 0..n_seq {
                        let vc = if si == 0 {
                            &first.caches[li]
                        } else {
                            &rest_rows[si - 1].0.caches[li]
                        };
                        kd[li * n_seq + si] = OpsBatchKvDesc {
                            k_cache_addr: vc.k_cache.gpu_address(),
                            v_cache_addr: vc.v_cache.gpu_address(),
                            k_scales_addr: vc.k_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                            v_scales_addr: vc.v_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                            kv_cap: vc.kv_cap as u32,
                            pad0: 0,
                        };
                    }
                }
            }
            kv_res_buf.reserve(n_seq * 4);
        }
        let tap_ids: Vec<usize> = capture_layers.map_or_else(Vec::new, |e| e.to_vec());
        if !tap_ids.is_empty() {
            first.ensure_external_taps(gpu, tap_ids.len())?;
        }
        let taps_buf_opt = (!tap_ids.is_empty()).then(|| first.taps.as_ref().unwrap().as_buf());

        // Pack all tokens' embeddings contiguously into first.scratch.x_cur.
        first.emb_scratch.clear();
        first.emb_scratch.reserve(total_rows * h);
        for &tok in first_row.1 {
            c.row_into(&first.embed_name, tok as usize, &mut first.emb_scratch)?;
        }
        for (_, toks, _, _) in rest_rows.iter() {
            for &tok in *toks {
                c.row_into(&first.embed_name, tok as usize, &mut first.emb_scratch)?;
            }
        }
        first
            .scratch
            .x_cur
            .as_mut_slice::<f32>(total_rows * h)
            .copy_from_slice(&first.emb_scratch);

        first.tape.clear();
        let x_cur = first.scratch.x_cur.as_buf();
        let x_norm = first.scratch.x_norm.as_buf();
        let xh = first.scratch.x_h.as_buf();
        let xs = first.scratch.x_sum.as_buf();
        let attn_q = first.scratch.attn_q.as_buf();
        let attn_k = first.scratch.attn_k.as_buf();
        let attn_v = first.scratch.attn_v.as_buf();
        let attn_gate = first.scratch.attn_gate.as_buf();
        let attn_out = first.scratch.attn_out.as_buf();
        let attn_proj_out = first.scratch.attn_proj_out.as_buf();
        let mlp_in = first.scratch.mlp_in.as_buf();
        let mlp_gate_out = first.scratch.mlp_gate_out.as_buf();
        let mlp_up_out = first.scratch.mlp_up_out.as_buf();
        let mlp_out = first.scratch.mlp_out.as_buf();
        let part_ml = first.scratch.part_ml.as_buf();
        let part_o = first.scratch.part_o.as_buf();

        first.tape.rms_norm(x_cur, None, None, x_cur, total_rows, h, eps, 0.0);
        if let Some(first_layer) = first.layers.first() {
            first.tape.rms_norm(
                x_cur,
                None,
                Some(first_layer.input_norm.as_buf()),
                x_norm,
                total_rows,
                h,
                eps,
                0.0,
            );
        }

        for li in 0..num_layers {
            let layer = &first.layers[li];
            if use_nax {
                first.tape.prep_half_sum(x_norm, xh, xs, total_rows, h);
            }
            first.tape.project_multi(
                &[
                    (layer.q_proj, attn_q),
                    (layer.k_proj, attn_k),
                    (layer.v_proj, attn_v),
                    (layer.gate_proj, attn_gate),
                ],
                x_norm,
                xh,
                xs,
                total_rows,
                use_nax,
            );

            // Per-sequence RoPE, KV write, and attention into each sequence's independent cache.
            if use_batch_attn {
                kv_res_buf.clear();
                for si in 0..n_seq {
                    let vc = if si == 0 {
                        &first.caches[li]
                    } else {
                        &rest_rows[si - 1].0.caches[li]
                    };
                    kv_res_buf.push(vc.k_cache.as_buf());
                    kv_res_buf.push(vc.v_cache.as_buf());
                    if let Some(ks) = &vc.k_scales {
                        kv_res_buf.push(ks.as_buf());
                    }
                    if let Some(vs) = &vc.v_scales {
                        kv_res_buf.push(vs.as_buf());
                    }
                }
                let bp = OpsBatchAttnParams {
                    total_rows: total_rows as u32,
                    n_seq: n_seq as u32,
                    nq: nq as u32,
                    nk: nk as u32,
                    head_dim: hd as u32,
                    sliding: layer.sliding as u32,
                    kv_mode: first.kv_mode,
                    has_gate: 1,
                    eps,
                    rope_theta: layer.rope_theta,
                    scale: attn_scale,
                    pad0: 0.0,
                };
                first.tape.batch_attn_stage(
                    attn_q,
                    attn_k,
                    attn_v,
                    Some(attn_gate),
                    first.batch_row_meta.as_buf(),
                    first.batch_kv_desc.at(li * n_seq * std::mem::size_of::<OpsBatchKvDesc>()),
                    attn_out,
                    bp,
                    &kv_res_buf,
                );
            } else {
                for (si, &(r_off, r_len, base_pos, _)) in spans.iter().enumerate() {
                    let vc = if si == 0 {
                        &first.caches[li]
                    } else {
                        &rest_rows[si - 1].0.caches[li]
                    };
                    let q_s = attn_q.at(r_off * q_dim * 4);
                    let k_s = attn_k.at(r_off * kv_dim * 4);
                    let v_s = attn_v.at(r_off * kv_dim * 4);
                    let g_s = attn_gate.at(r_off * q_dim * 4);
                    let o_s = attn_out.at(r_off * q_dim * 4);
                    first.tape.qk_norm_rope_ex(
                        q_s,
                        None,
                        true,
                        None,
                        r_len,
                        nq,
                        hd,
                        base_pos,
                        eps,
                        layer.rope_theta,
                    );
                    first.tape.qk_norm_rope_ex(
                        k_s,
                        None,
                        true,
                        None,
                        r_len,
                        nk,
                        hd,
                        base_pos,
                        eps,
                        layer.rope_theta,
                    );
                    let attn_p = OpsAttnParams {
                        count: r_len as u32,
                        base_pos: base_pos as u32,
                        nq: nq as u32,
                        nk: nk as u32,
                        head_dim: hd as u32,
                        kv_cap: vc.kv_cap as u32,
                        sliding: layer.sliding as u32,
                        d_rel: 0,
                        rel_extent: 0,
                        has_sink: 0,
                        has_gate: 1,
                        kv_int8: first.kv_mode,
                        scale: attn_scale,
                        splits: SPLIT_K_PARTS,
                        k_clip_thresh: 0.0,
                        v_norm_eps: 0.0,
                    };
                    first.tape.kv_write(
                        k_s,
                        v_s,
                        vc.k_cache.as_buf(),
                        vc.v_cache.as_buf(),
                        vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                        vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                        attn_p,
                    );
                    first.tape.attn_flash_tree_with_xh(
                        q_s,
                        vc.k_cache.as_buf(),
                        vc.v_cache.as_buf(),
                        vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                        vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                        None,
                        None,
                        None,
                        Some(g_s),
                        o_s,
                        None,
                        Some(part_ml),
                        Some(part_o),
                        None,
                        attn_p,
                    );
                }
            }

            if use_nax {
                first.tape.prep_half_sum(attn_out, xh, xs, total_rows, q_dim);
            }
            first.tape.project_with_prepped_xh(
                layer.o_proj,
                attn_out,
                xh,
                xs,
                attn_proj_out,
                total_rows,
                use_nax,
                false,
            );
            first.tape.norm_resid_norm(
                attn_proj_out,
                x_cur,
                layer.post_attn_norm.as_buf(),
                Some(layer.pre_ffn_norm.as_buf()),
                Some(mlp_in),
                total_rows,
                h,
                post_eps,
                eps,
            );
            if use_nax {
                first.tape.prep_half_sum(mlp_in, xh, xs, total_rows, h);
            }
            first.tape.project_multi(
                &[
                    (layer.mlp_gate, mlp_gate_out),
                    (layer.mlp_up, mlp_up_out),
                ],
                mlp_in,
                xh,
                xs,
                total_rows,
                use_nax,
            );
            first.tape.swiglu_mul(mlp_gate_out, mlp_up_out, mlp_gate_out, total_rows * inter);
            if use_nax {
                first.tape.prep_half_sum(mlp_gate_out, xh, xs, total_rows, inter);
            }
            first.tape.project(layer.mlp_down, mlp_gate_out, xh, xs, mlp_out, total_rows, use_nax);
            let next_input_norm = first.layers.get(li + 1).map(|nl| nl.input_norm.as_buf());
            first.tape.norm_resid_norm(
                mlp_out,
                x_cur,
                layer.post_ffn_norm.as_buf(),
                next_input_norm,
                next_input_norm.map(|_| x_norm),
                total_rows,
                h,
                post_eps,
                eps,
            );

            if let Some(taps_buf) = taps_buf_opt {
                for (ti, &tid) in tap_ids.iter().enumerate() {
                    if tid == li {
                        first.tape.copy_buf(x_cur, taps_buf.at(ti * block_bytes), block_bytes);
                    }
                }
            }
        }

        let n_tiles = first.cfg.unpadded_vocab.div_ceil(512);
        let mut emit_rows: Vec<(usize, usize)> = Vec::new(); // (seq_idx, n_logit_rows)
        let n_head_rows = if verify_all {
            first.tape.rms_norm(
                x_cur,
                None,
                Some(first.final_norm.as_buf()),
                x_norm,
                total_rows,
                h,
                eps,
                0.0,
            );
            first.tape.lm_head_batch(
                first.lm_head,
                x_norm,
                xh,
                xs,
                Some(first.scratch.win_ids.as_buf()),
                Some(first.scratch.win_vals.as_buf()),
                None,
                first.scratch.logits.as_buf(),
                total_rows,
                h,
                first.cfg.vocab,
                first.cfg.unpadded_vocab,
                false,
                first.cfg.final_logit_softcap,
                n_tiles,
            );
            for (si, &(_, r_len, _, _)) in spans.iter().enumerate() {
                emit_rows.push((si, r_len));
            }
            total_rows
        } else {
            let emitting: Vec<(usize, usize, usize)> = spans
                .iter()
                .enumerate()
                .filter_map(|(si, &(r_off, r_len, _, emit))| emit.then_some((si, r_off, r_len)))
                .collect();
            let n_emit = emitting.len();
            if n_emit > 0 {
                let all_single_emit = n_emit == n_seq && spans.iter().all(|s| s.1 == 1);
                let head_in = if all_single_emit {
                    x_cur
                } else {
                    for (ei, &(_, r_off, r_len)) in emitting.iter().enumerate() {
                        first.tape.copy_buf(
                            x_cur.at((r_off + r_len - 1) * h * 4),
                            mlp_in.at(ei * h * 4),
                            h * 4,
                        );
                    }
                    mlp_in
                };
                first.tape.rms_norm(
                    head_in,
                    None,
                    Some(first.final_norm.as_buf()),
                    x_norm,
                    n_emit,
                    h,
                    eps,
                    0.0,
                );
                if n_emit == 1 {
                    first.tape.lm_head_greedy(
                        first.lm_head,
                        x_norm,
                        first.scratch.win_ids.as_buf(),
                        first.scratch.win_vals.as_buf(),
                        first.scratch.logits.as_buf(),
                        first.cfg.vocab,
                        first.cfg.unpadded_vocab,
                        first.cfg.final_logit_softcap,
                    );
                } else {
                    first.tape.lm_head_batch(
                        first.lm_head,
                        x_norm,
                        xh,
                        xs,
                        Some(first.scratch.win_ids.as_buf()),
                        Some(first.scratch.win_vals.as_buf()),
                        None,
                        first.scratch.logits.as_buf(),
                        n_emit,
                        h,
                        first.cfg.vocab,
                        first.cfg.unpadded_vocab,
                        false,
                        first.cfg.final_logit_softcap,
                        n_tiles,
                    );
                }
                for (si, _, _) in emitting {
                    emit_rows.push((si, 1));
                }
            }
            n_emit
        };

        first.tape.execute(gpu, &[])?;
        first.tape.clear();

        let mut results: Vec<(Vec<u32>, Vec<Vec<f32>>)> =
            (0..n_seq).map(|_| (Vec::new(), Vec::new())).collect();

        if n_head_rows > 0 {
            let wids = first.scratch.win_ids.as_slice::<u32>(n_head_rows * n_tiles);
            let wvals = first.scratch.win_vals.as_slice::<f32>(n_head_rows * n_tiles);
            let mut cursor = 0usize;
            for (si, n_r) in emit_rows {
                let mut winners = Vec::with_capacity(n_r);
                for _ in 0..n_r {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    let off = cursor * n_tiles;
                    for (&id, &v) in wids[off..off + n_tiles]
                        .iter()
                        .zip(wvals[off..off + n_tiles].iter())
                    {
                        if v > best_v || (v == best_v && id < best_i) {
                            best_v = v;
                            best_i = id;
                        }
                    }
                    winners.push(best_i);
                    cursor += 1;
                }
                results[si].0 = winners;
            }
        }

        if !tap_ids.is_empty() {
            let n_taps = tap_ids.len();
            let taps_sl = first.taps.as_ref().unwrap().as_slice::<f32>(n_taps * total_rows * h);
            for (si, &(r_off, r_len, _, _)) in spans.iter().enumerate() {
                let mut seq_caps = Vec::with_capacity(r_len);
                for r in r_off..r_off + r_len {
                    let mut cat = Vec::with_capacity(n_taps * h);
                    for ti in 0..n_taps {
                        let off = (ti * total_rows + r) * h;
                        cat.extend_from_slice(&taps_sl[off..off + h]);
                    }
                    seq_caps.push(cat);
                }
                results[si].1 = seq_caps;
            }
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn write_st(path: &Path, tensors: &[(&str, &[usize], Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, shape, data) in tensors {
            let start = blob.len();
            for &v in data {
                blob.extend_from_slice(&crate::quant::f32_to_bf16(v).to_le_bytes());
            }
            let end = blob.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + blob.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&blob);
        fs::write(path, out).unwrap();
    }

    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((x >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * scale * 2.0
            })
            .collect()
    }

    #[test]
    fn muse_glimmer_batched_decode_matches_serial_bit_exact() {
        let dir = std::env::temp_dir().join(format!("emlx_mg_batch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (h, inter, vocab, nq, nk, hd, nl) = (256usize, 512usize, 640usize, 8usize, 4usize, 32usize, 2usize);
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let cfg = serde_json::json!({
            "architectures": ["MuseGlimmerForCausalLM"],
            "model_type": "muse_glimmer",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "sliding_window": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 1.0,
            "output_multiplier": 0.5,
            "final_logit_softcapping": 20.0,
            "max_position_embeddings": 128,
        });
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        owned.push(("language_model.model.embed_tokens.weight".into(), vec![vocab, h], det_vec(vocab * h, 1, 0.25)));
        owned.push(("language_model.model.norm.weight".into(), vec![h], det_vec(h, 2, 0.05).into_iter().map(|v| 1.0 + v).collect()));
        owned.push(("language_model.lm_head.weight".into(), vec![vocab, h], det_vec(vocab * h, 3, 0.25)));
        for li in 0..nl {
            let p = format!("language_model.model.layers.{li}");
            let s = (li as u64 + 1) * 100;
            for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                owned.push((format!("{p}.{nm}.weight"), vec![h], det_vec(h, s + nm.len() as u64, 0.05)));
            }
            owned.push((format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], det_vec(q_dim * h, s + 10, 0.2)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h], det_vec(kv_dim * h, s + 11, 0.2)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h], det_vec(kv_dim * h, s + 12, 0.2)));
            owned.push((format!("{p}.self_attn.gate_proj.weight"), vec![q_dim, h], det_vec(q_dim * h, s + 13, 0.2)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], det_vec(h * q_dim, s + 14, 0.2)));
            owned.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h], det_vec(inter * h, s + 20, 0.2)));
            owned.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h], det_vec(inter * h, s + 21, 0.2)));
            owned.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter], det_vec(h * inter, s + 22, 0.2)));
        }
        let refs: Vec<(&str, &[usize], Vec<f32>)> = owned
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.as_slice(), v.clone()))
            .collect();
        write_st(&dir.join("model.safetensors"), &refs);

        let prompts: [&[u32]; 4] = [&[1, 5], &[2, 7, 9], &[3, 4, 6, 8, 10], &[11, 12, 13, 14]];
        for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int4] {
            let mut ckpt = unsafe { Checkpoint::open(&dir) }.unwrap();
            ckpt.set_shared_cache_bytes(64 << 20);
            ckpt.set_kv_cache(kv_mode);

            // Serial reference
            let mut serial_out = Vec::new();
            for pr in &prompts {
                let mut m = MuseGlimmer::new(&ckpt).unwrap();
                let mut seq = Vec::new();
                let (_, ids, _) = m.forward_tokens_capturing(&ckpt, pr, 0, false, true, None).unwrap();
                let mut last = ids.unwrap();
                seq.push(last);
                let mut pos = pr.len();
                for _ in 0..4 {
                    let (_, ids, _) = m.forward_tokens_capturing(&ckpt, &[last], pos, false, true, None).unwrap();
                    last = ids.unwrap();
                    seq.push(last);
                    pos += 1;
                }
                serial_out.push(seq);
            }

            // Batched staggered prefill + 4 decode steps (1 Metal wait per step!)
            let mut models: Vec<MuseGlimmer> = (0..4).map(|_| MuseGlimmer::new(&ckpt).unwrap()).collect();
            let mut pos = [0usize; 4];
            let mut batched_out: Vec<Vec<u32>> = vec![Vec::new(); 4];
            let mut last = [0u32; 4];
            {
                let waits_before = ckpt.metal_waits();
                let mut iter = models.iter_mut();
                let m0 = iter.next().unwrap();
                let m1 = iter.next().unwrap();
                let m2 = iter.next().unwrap();
                let m3 = iter.next().unwrap();
                let mut batch = vec![
                    (m0, prompts[0], 0usize, true),
                    (m1, prompts[1], 0usize, true),
                    (m2, prompts[2], 0usize, true),
                    (m3, prompts[3], 0usize, true),
                ];
                let res = MuseGlimmer::forward_batch_capturing(&ckpt, &mut batch, false, None).unwrap();
                assert_eq!(ckpt.metal_waits() - waits_before, 1, "expected 1 Metal wait for batched prefill");
                for i in 0..4 {
                    last[i] = res[i].0[0];
                    batched_out[i].push(last[i]);
                    pos[i] = prompts[i].len();
                }
            }
            for step in 0..4 {
                let waits_before = ckpt.metal_waits();
                let t0 = [last[0]];
                let t1 = [last[1]];
                let t2 = [last[2]];
                let t3 = [last[3]];
                let mut iter = models.iter_mut();
                let m0 = iter.next().unwrap();
                let m1 = iter.next().unwrap();
                let m2 = iter.next().unwrap();
                let m3 = iter.next().unwrap();
                let mut batch = vec![
                    (m0, &t0[..], pos[0], true),
                    (m1, &t1[..], pos[1], true),
                    (m2, &t2[..], pos[2], true),
                    (m3, &t3[..], pos[3], true),
                ];
                let res = MuseGlimmer::forward_batch_capturing(&ckpt, &mut batch, false, None).unwrap();
                assert_eq!(
                    ckpt.metal_waits() - waits_before,
                    1,
                    "expected 1 Metal wait at batched decode step {step}"
                );
                for i in 0..4 {
                    last[i] = res[i].0[0];
                    batched_out[i].push(last[i]);
                    pos[i] += 1;
                }
            }
            assert_eq!(batched_out, serial_out, "MuseGlimmer batched vs serial mismatch ({kv_mode:?})");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_glimmer_batched_large_waves_match_serial() {
        let dir = std::env::temp_dir().join(format!("emlx_mg_batch_lg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (h, inter, vocab, nq, nk, hd, nl) = (256usize, 512usize, 640usize, 16usize, 1usize, 32usize, 2usize);
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let cfg = serde_json::json!({
            "architectures": ["MuseGlimmerForCausalLM"],
            "model_type": "muse_glimmer",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "sliding_window": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 1.0,
            "output_multiplier": 0.5,
            "final_logit_softcapping": 20.0,
            "max_position_embeddings": 128,
        });
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        owned.push(("language_model.model.embed_tokens.weight".into(), vec![vocab, h], det_vec(vocab * h, 10, 0.25)));
        owned.push(("language_model.model.norm.weight".into(), vec![h], det_vec(h, 20, 0.05).into_iter().map(|v| 1.0 + v).collect()));
        owned.push(("language_model.lm_head.weight".into(), vec![vocab, h], det_vec(vocab * h, 30, 0.25)));
        for li in 0..nl {
            let p = format!("language_model.model.layers.{li}");
            let s = (li as u64 + 3) * 100;
            for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                owned.push((format!("{p}.{nm}.weight"), vec![h], det_vec(h, s + nm.len() as u64, 0.05)));
            }
            owned.push((format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], det_vec(q_dim * h, s + 10, 0.2)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h], det_vec(kv_dim * h, s + 11, 0.2)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h], det_vec(kv_dim * h, s + 12, 0.2)));
            owned.push((format!("{p}.self_attn.gate_proj.weight"), vec![q_dim, h], det_vec(q_dim * h, s + 13, 0.2)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], det_vec(h * q_dim, s + 14, 0.2)));
            owned.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h], det_vec(inter * h, s + 20, 0.2)));
            owned.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h], det_vec(inter * h, s + 21, 0.2)));
            owned.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter], det_vec(h * inter, s + 22, 0.2)));
        }
        let refs: Vec<(&str, &[usize], Vec<f32>)> = owned
            .iter()
            .map(|(n, sh, v)| (n.as_str(), sh.as_slice(), v.clone()))
            .collect();
        write_st(&dir.join("model.safetensors"), &refs);

        for kv_mode in [KvCacheMode::Fp16, KvCacheMode::Int4] {
            let mut ckpt = unsafe { Checkpoint::open(&dir) }.unwrap();
            ckpt.set_shared_cache_bytes(64 << 20);
            ckpt.set_kv_cache(kv_mode);

            for batch_n in [16usize, 32usize, 40usize] {
                let prompts: Vec<Vec<u32>> = (0..batch_n)
                    .map(|i| {
                        let base = (i as u32 * 13) % 500 + 1;
                        let len = 1 + (i % 3);
                        (0..len).map(|j| base + j as u32).collect()
                    })
                    .collect();

                let mut serial_out = Vec::with_capacity(batch_n);
                for pr in &prompts {
                    let mut m = MuseGlimmer::new(&ckpt).unwrap();
                    let mut seq = Vec::new();
                    let (_, ids, _) = m.forward_tokens_capturing(&ckpt, pr, 0, false, true, None).unwrap();
                    let mut last = ids.unwrap();
                    seq.push(last);
                    let (_, ids, _) = m.forward_tokens_capturing(&ckpt, &[last], pr.len(), false, true, None).unwrap();
                    last = ids.unwrap();
                    seq.push(last);
                    serial_out.push(seq);
                }

                let mut models: Vec<MuseGlimmer> = (0..batch_n)
                    .map(|_| MuseGlimmer::new(&ckpt).unwrap())
                    .collect();
                let mut pos: Vec<usize> = vec![0; batch_n];
                let mut last: Vec<u32> = vec![0; batch_n];
                let mut batched_out: Vec<Vec<u32>> = vec![Vec::new(); batch_n];

                {
                    let waits_before = ckpt.metal_waits();
                    let mut batch: Vec<(&mut MuseGlimmer, &[u32], usize, bool)> = models
                        .iter_mut()
                        .zip(&prompts)
                        .map(|(m, pr)| (m, pr.as_slice(), 0usize, true))
                        .collect();
                    let res = MuseGlimmer::forward_batch_capturing(&ckpt, &mut batch, false, None).unwrap();
                    assert_eq!(
                        ckpt.metal_waits() - waits_before,
                        1,
                        "expected 1 Metal wait for batched prefill B={batch_n}"
                    );
                    for i in 0..batch_n {
                        last[i] = res[i].0[0];
                        batched_out[i].push(last[i]);
                        pos[i] = prompts[i].len();
                    }
                }
                {
                    let waits_before = ckpt.metal_waits();
                    let toks: Vec<[u32; 1]> = last.iter().map(|&t| [t]).collect();
                    let mut batch: Vec<(&mut MuseGlimmer, &[u32], usize, bool)> = models
                        .iter_mut()
                        .zip(&toks)
                        .zip(&pos)
                        .map(|((m, tk), &p)| (m, &tk[..], p, true))
                        .collect();
                    let res = MuseGlimmer::forward_batch_capturing(&ckpt, &mut batch, false, None).unwrap();
                    assert_eq!(
                        ckpt.metal_waits() - waits_before,
                        1,
                        "expected 1 Metal wait for batched decode B={batch_n}"
                    );
                    for i in 0..batch_n {
                        batched_out[i].push(res[i].0[0]);
                    }
                }
                assert_eq!(
                    batched_out, serial_out,
                    "MuseGlimmer batched vs serial mismatch (B={batch_n}, kv={kv_mode:?})"
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
