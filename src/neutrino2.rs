//! Native Neutrino-2 (`FV51MAC1`) loader & Metal inference engine.
//!
//! Runs Fermion Research's ultra-compressed 4.84 GB Inkling-2-Mini (`inkling2_loop_text`:
//! 24 physical layers, 42 visits with 3x looped core 6..18, 128 trellis MoE experts top-8,
//! NF4/NF5 rotated attention with rank-32 EoRA on L06..L17, 4-tier hybrid LM head) directly
//! from mmap'd `neutrino-2-mac.weights` with zero-copy Metal buffers.

use crate::checkpoint::{Checkpoint, KvCacheMode, LoopConfig as InferLoopConfig, LoopMode};
use crate::linear::{Linear, Packed};
use crate::ops::{OpsAttnParams, OpsBuf, OpsBuffer, OpsConvRestoreItem, OpsRouteParams, OpsTape};
use half::f16;
use memmap2::{Mmap, MmapOptions};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const PREFILL_CHUNK: usize = 512;
const SPLIT_K_PARTS: u32 = 32;
const DRAFT_MAX_CTX: usize = 32_768;
const VERIFY_MAX_TOK: usize = 16;

const NF3: [f32; 8] = [
    -2.150_27, -1.342_163_2, -0.754_518_3, -0.24446087,
     0.24446087,  0.754_518_3,  1.342_163_2,  2.150_27,
];
const NF4: [f32; 16] = [
    -2.726_966, -2.062_472_8, -1.611_323_5, -1.249_585_6,
    -0.93621256, -0.65164982, -0.38449003, -0.12710575,
     0.12710575,  0.38449003,  0.65164982,  0.93621256,
     1.249_585_6,  1.611_323_5,  2.062_472_8,  2.726_966,
];

#[derive(Clone, Debug)]
struct N2Entry {
    offset: usize,
    nbytes: usize,
    _dtype: String,
    _shape: Vec<usize>,
}

pub(crate) struct Neutrino2File {
    mmap: Mmap,
    pub(crate) config: Value,
    attn_bits: HashMap<String, u32>,
    head_n4: usize,
    head_n3: usize,
    head_nt: usize,
    head_n0: usize,
    embed_tail_r: usize,
    entries: HashMap<String, N2Entry>,
}

impl Neutrino2File {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("neutrino2: open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len < 16 {
            return Err(format!("neutrino2: file too small: {}", path.display()));
        }
        // SAFETY: immutable weights file mapped read-only for the lifetime of Neutrino2File.
        let mmap = unsafe { MmapOptions::new().map_copy_read_only(&file) }
            .map_err(|e| format!("neutrino2: mmap {}: {e}", path.display()))?;
        if &mmap[..8] != b"FV51MAC1" {
            return Err(format!("neutrino2: bad magic in {}", path.display()));
        }
        let mlen = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        if 16 + mlen > mmap.len() {
            return Err("neutrino2: truncated JSON manifest".into());
        }
        let man: Value = serde_json::from_slice(&mmap[16..16 + mlen])
            .map_err(|e| format!("neutrino2: invalid manifest JSON: {e}"))?;
        let config = man.get("config").cloned().ok_or("neutrino2: missing config")?;
        let mut attn_bits = HashMap::new();
        if let Some(obj) = man.get("attn_bits").and_then(Value::as_object) {
            for (k, v) in obj {
                if let Some(b) = v.as_u64() {
                    attn_bits.insert(k.clone(), b as u32);
                }
            }
        }
        let hm = man.get("head_meta").ok_or("neutrino2: missing head_meta")?;
        let head_n4 = hm["n4"].as_u64().ok_or("neutrino2: bad n4")? as usize;
        let head_n3 = hm["n3"].as_u64().ok_or("neutrino2: bad n3")? as usize;
        let head_nt = hm["nt"].as_u64().ok_or("neutrino2: bad nt")? as usize;
        let head_n0 = hm["n0"].as_u64().ok_or("neutrino2: bad n0")? as usize;
        let embed_tail_r = man
            .get("embed_meta")
            .and_then(|e| e.get("tail_r"))
            .and_then(Value::as_u64)
            .unwrap_or(7) as usize;
        let mut entries = HashMap::new();
        let arr = man["entries"].as_array().ok_or("neutrino2: missing entries")?;
        for e in arr {
            let name = e["name"].as_str().ok_or("neutrino2: entry missing name")?.to_owned();
            let offset = e["offset"].as_u64().ok_or("neutrino2: entry missing offset")? as usize;
            let nbytes = e["nbytes"].as_u64().ok_or("neutrino2: entry missing nbytes")? as usize;
            if offset + nbytes > mmap.len() {
                return Err(format!("neutrino2: entry {name} out of bounds"));
            }
            let dtype = e["dtype"].as_str().unwrap_or("").to_owned();
            let shape = e["shape"]
                .as_array()
                .map(|s| s.iter().filter_map(Value::as_u64).map(|n| n as usize).collect())
                .unwrap_or_default();
            entries.insert(name, N2Entry { offset, nbytes, _dtype: dtype, _shape: shape });
        }
        Ok(Self {
            mmap,
            config,
            attn_bits,
            head_n4,
            head_n3,
            head_nt,
            head_n0,
            embed_tail_r,
            entries,
        })
    }

    pub(crate) fn is_fv51mac1(path: &Path) -> bool {
        let Ok(mut f) = File::open(path) else { return false };
        let mut mag = [0u8; 8];
        use std::io::Read;
        f.read_exact(&mut mag).is_ok() && &mag == b"FV51MAC1"
    }

    fn slice(&self, name: &str) -> Result<&[u8], String> {
        let e = self.entries.get(name).ok_or_else(|| format!("neutrino2: missing entry {name}"))?;
        Ok(&self.mmap[e.offset..e.offset + e.nbytes])
    }

    fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let b = self.slice(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("neutrino2: {name} len {} not multiple of 4", b.len()));
        }
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn read_u32_vec(&self, name: &str) -> Result<Vec<u32>, String> {
        let b = self.slice(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("neutrino2: {name} len {} not multiple of 4", b.len()));
        }
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn f32_to_f16_buf(&self, gpu: &Linear, name: &str) -> Result<OpsBuffer, String> {
        let vals = self.read_f32_vec(name)?;
        let mut buf = OpsBuffer::new(gpu, vals.len() * 2, true)?;
        let dst = buf.as_mut_slice::<u16>(vals.len());
        for (d, &v) in dst.iter_mut().zip(&vals) {
            *d = f16::from_f32(v).to_bits();
        }
        Ok(buf)
    }

    pub(crate) fn is_feag3m01(path: &Path) -> bool {
        let Ok(mut f) = File::open(path) else { return false };
        let mut mag = [0u8; 8];
        use std::io::Read;
        f.read_exact(&mut mag).is_ok() && &mag == b"FEAG3M01"
    }
}

pub(crate) fn resolve_draft_file(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Neutrino2File::is_feag3m01(path).then(|| path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let mut cands = vec![
        path.join("neutrino-2-draft-mac-v4.weights"),
        path.join("neutrino-2-draft-mac.weights"),
    ];
    if let Some(parent) = path.parent() {
        cands.push(parent.join("Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights"));
        cands.push(parent.join("Neutrino-2-Draft/neutrino-2-draft-mac.weights"));
    }
    cands.into_iter().find(|p| p.is_file() && Neutrino2File::is_feag3m01(p))
}

struct N2DraftFile {
    mmap: Mmap,
    config: Value,
    entries: HashMap<String, N2Entry>,
}

impl N2DraftFile {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("neutrino2-draft: open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len < 16 {
            return Err(format!("neutrino2-draft: file too small: {}", path.display()));
        }
        // SAFETY: immutable draft weights file mapped read-only for lifetime of N2DraftFile.
        let mmap = unsafe { MmapOptions::new().map_copy_read_only(&file) }
            .map_err(|e| format!("neutrino2-draft: mmap {}: {e}", path.display()))?;
        if &mmap[..8] != b"FEAG3M01" {
            return Err(format!("neutrino2-draft: bad magic in {}", path.display()));
        }
        let mlen = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        if 16 + mlen > mmap.len() {
            return Err("neutrino2-draft: truncated JSON manifest".into());
        }
        let man: Value = serde_json::from_slice(&mmap[16..16 + mlen])
            .map_err(|e| format!("neutrino2-draft: invalid manifest JSON: {e}"))?;
        let config = man.get("config").cloned().ok_or("neutrino2-draft: missing config")?;
        let mut entries = HashMap::new();
        for e in man["entries"].as_array().ok_or("neutrino2-draft: missing entries")? {
            let name = e["name"].as_str().ok_or("neutrino2-draft: entry missing name")?.to_owned();
            let offset = e["offset"].as_u64().ok_or("neutrino2-draft: entry missing offset")? as usize;
            let nbytes = e["nbytes"].as_u64().ok_or("neutrino2-draft: entry missing nbytes")? as usize;
            if offset + nbytes > mmap.len() {
                return Err(format!("neutrino2-draft: entry {name} out of bounds"));
            }
            let dtype = e["dtype"].as_str().unwrap_or("").to_owned();
            let shape = e["shape"]
                .as_array()
                .map(|s| s.iter().filter_map(Value::as_u64).map(|n| n as usize).collect())
                .unwrap_or_default();
            entries.insert(name, N2Entry { offset, nbytes, _dtype: dtype, _shape: shape });
        }
        Ok(Self { mmap, config, entries })
    }

    fn slice(&self, name: &str) -> Result<&[u8], String> {
        let e = self.entries.get(name).ok_or_else(|| format!("neutrino2-draft: missing entry {name}"))?;
        Ok(&self.mmap[e.offset..e.offset + e.nbytes])
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let b = self.slice(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("neutrino2-draft: {name} len {} not multiple of 4", b.len()));
        }
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn read_i32_vec(&self, name: &str) -> Result<Vec<u32>, String> {
        let b = self.slice(name)?;
        if b.len() % 4 != 0 {
            return Err(format!("neutrino2-draft: {name} len {} not multiple of 4", b.len()));
        }
        Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect())
    }
}

fn wrap_zc_raw(
    raw: &[u8],
    gpu: &Linear,
    packed_pool: &mut Vec<Packed>,
    label: &str,
) -> Result<ZcBuf, String> {
    // SAFETY: owner file outlives `packed_pool` because `_packed` is declared before `_file`.
    let p = unsafe { gpu.wrap_readonly(raw) }
        .ok_or_else(|| format!("neutrino2-draft: wrap_readonly failed for {label} ({} B)", raw.len()))?;
    let ptr = p.handle.as_ptr();
    let off = p.offset;
    packed_pool.push(p);
    Ok(ZcBuf { ptr, off })
}

struct N2DraftNf {
    pay: ZcBuf,
    sc: ZcBuf,
}

struct N2DraftLayer {
    in_norm: OpsBuffer,
    post_norm: OpsBuffer,
    q_norm: OpsBuffer,
    k_norm: OpsBuffer,
    k_norm_ctx: OpsBuffer,
    q: N2DraftNf,
    k: N2DraftNf,
    v: N2DraftNf,
    k_ctx: N2DraftNf,
    v_ctx: N2DraftNf,
    o: N2DraftNf,
    gate: N2DraftNf,
    up: N2DraftNf,
    down: N2DraftNf,
    window: usize,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
}

struct Neutrino2Draft {
    hidden: usize,
    inter: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    eps: f32,
    rope_theta: f32,
    tap_visits: [usize; 3],
    mix_buf: OpsBuffer,
    norms_buf: OpsBuffer,
    rec_norm_scaled: OpsBuffer,
    step_bias: OpsBuffer,
    norm_weight: OpsBuffer,
    layers: Vec<N2DraftLayer>,
    tap_cap: usize,
    taps: [OpsBuffer; 4],
    mix_out: OpsBuffer,
    ctx_k: OpsBuffer,
    ctx_v: OpsBuffer,
    emb_in: OpsBuffer,
    h_cur: OpsBuffer,
    rec_cur: OpsBuffer,
    x_norm: OpsBuffer,
    x_rot: OpsBuffer,
    q: OpsBuffer,
    k: OpsBuffer,
    v: OpsBuffer,
    attn_out: OpsBuffer,
    o_out: OpsBuffer,
    gate: OpsBuffer,
    up: OpsBuffer,
    mlp_mid: OpsBuffer,
    mlp_out: OpsBuffer,
    logits: OpsBuffer,
    head_t1_out: OpsBuffer,
    head_t2_out: OpsBuffer,
    head_t3_out: OpsBuffer,
    head_t0_out: OpsBuffer,
    verify_win_ids: OpsBuffer,
    verify_win_vals: OpsBuffer,
    vocab_ids_gpu: OpsBuffer,
    proposed_toks: OpsBuffer,
    proposed_probs: OpsBuffer,
    ctx_len: usize,
    // Declared BEFORE `_file` so every zero-copy MTLBuffer drops before munmap!
    _packed: Vec<Packed>,
    _file: N2DraftFile,
}

impl Neutrino2Draft {
    fn open(path: &Path, gpu: &Linear, target_cfg: &N2Config, head_n4: usize, head_n3: usize, head_nt: usize, head_n0: usize) -> Result<Self, String> {
        let file = N2DraftFile::open(path)?;
        let dc = &file.config;
        let hidden = dc["hidden_size"].as_u64().unwrap_or(target_cfg.hidden as u64) as usize;
        let inter = dc["intermediate_size"].as_u64().unwrap_or(9216) as usize;
        let nq = dc["num_attention_heads"].as_u64().unwrap_or(24) as usize;
        let nk = dc["num_key_value_heads"].as_u64().unwrap_or(8) as usize;
        let hd = dc["head_dim"].as_u64().unwrap_or(128) as usize;
        let eps = dc["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = dc["rope_theta"].as_f64().unwrap_or(1_000_000.0) as f32;
        let n_layers = dc["num_hidden_layers"].as_u64().unwrap_or(3) as usize;
        let t_ids: Vec<usize> = dc["target_layer_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
            .unwrap_or_else(|| vec![17, 29, 41, 48]);
        let tap_visits = [
            t_ids.first().copied().unwrap_or(17),
            t_ids.get(1).copied().unwrap_or(29),
            t_ids.get(2).copied().unwrap_or(41),
        ];
        let windows: Vec<usize> = dc["layer_windows"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
            .unwrap_or_else(|| vec![1024, 8192, 1024]);
        let vocab_ids = file.read_i32_vec("vocab_ids")?;
        if vocab_ids.len() != head_n4 + head_n0 {
            return Err(format!("neutrino2-draft: vocab_ids len {} != head_n4+head_n0 ({})", vocab_ids.len(), head_n4 + head_n0));
        }

        let mut tap_norms = Vec::with_capacity(4);
        for i in 0..4 {
            tap_norms.push(file.read_f32_vec(&format!("tap_norm.{i}"))?);
        }
        let fuse = file.read_f32_vec("fuse_ch_weight")?;
        let mut mix = vec![0.0f32; 16 * hidden];
        for m in 0..4 {
            #[expect(clippy::needless_range_loop)]
            for i in 0..4 {
                let tn = &tap_norms[i];
                #[expect(clippy::needless_range_loop)]
                for c in 0..hidden {
                    let idx = (m * 4 + i) * hidden + c;
                    mix[idx] = fuse[idx] * tn[c];
                }
            }
        }
        let mix_buf = upload_f32(gpu, &mix)?;

        let mut norms = Vec::with_capacity(4 * hidden);
        for i in 0..n_layers.min(3) {
            norms.extend(file.read_f32_vec(&format!("E{i}.dflare_norm"))?);
        }
        let in_dn = file.read_f32_vec("input_dflare_norm")?;
        let gate_tgt = file.read_f32_vec("gate_tgt")?;
        for c in 0..hidden { norms.push(in_dn[c] * gate_tgt[c]); }
        let norms_buf = upload_f32(gpu, &norms)?;

        let rec_n = file.read_f32_vec("rec_norm")?;
        let gate_rec = file.read_f32_vec("gate_rec")?;
        let rec_scaled: Vec<f32> = rec_n.iter().zip(&gate_rec).map(|(a, b)| a * b).collect();
        let rec_norm_scaled = upload_f32(gpu, &rec_scaled)?;
        let step_bias = upload_f32(gpu, &file.read_f32_vec("step_bias")?)?;
        let norm_weight = upload_f32(gpu, &file.read_f32_vec("norm.weight")?)?;

        let mut packed = Vec::with_capacity(64);
        let load_nf = |packed: &mut Vec<Packed>, name: &str| -> Result<N2DraftNf, String> {
            let pay = wrap_zc_raw(file.slice(&format!("{name}.pay"))?, gpu, packed, &format!("{name}.pay"))?;
            let sc = wrap_zc_raw(file.slice(&format!("{name}.sc"))?, gpu, packed, &format!("{name}.sc"))?;
            Ok(N2DraftNf { pay, sc })
        };
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let pfx = format!("E{i}");
            let window = windows.get(i).copied().unwrap_or(1024);
            let kv_cap = (window + PREFILL_CHUNK).next_power_of_two();
            let kv_bytes = kv_cap * nk * hd * 2;
            layers.push(N2DraftLayer {
                in_norm: upload_f32(gpu, &file.read_f32_vec(&format!("{pfx}.in_norm"))?)?,
                post_norm: upload_f32(gpu, &file.read_f32_vec(&format!("{pfx}.post_norm"))?)?,
                q_norm: upload_f32(gpu, &file.read_f32_vec(&format!("{pfx}.q_norm"))?)?,
                k_norm: upload_f32(gpu, &file.read_f32_vec(&format!("{pfx}.k_norm"))?)?,
                k_norm_ctx: upload_f32(gpu, &file.read_f32_vec(&format!("{pfx}.k_norm_ctx"))?)?,
                q: load_nf(&mut packed, &format!("{pfx}.attn.q_proj"))?,
                k: load_nf(&mut packed, &format!("{pfx}.attn.k_proj"))?,
                v: load_nf(&mut packed, &format!("{pfx}.attn.v_proj"))?,
                k_ctx: load_nf(&mut packed, &format!("{pfx}.attn.k_proj_ctx"))?,
                v_ctx: load_nf(&mut packed, &format!("{pfx}.attn.v_proj_ctx"))?,
                o: load_nf(&mut packed, &format!("{pfx}.attn.o_proj"))?,
                gate: load_nf(&mut packed, &format!("{pfx}.mlp.gate_proj"))?,
                up: load_nf(&mut packed, &format!("{pfx}.mlp.up_proj"))?,
                down: load_nf(&mut packed, &format!("{pfx}.mlp.down_proj"))?,
                window,
                kv_cap,
                k_cache: OpsBuffer::new(gpu, kv_bytes, false)?,
                v_cache: OpsBuffer::new(gpu, kv_bytes, false)?,
            });
        }
        let tap_cap = VERIFY_MAX_TOK;
        let q_dim = nq * hd;
        let kv_dim = nk * hd;
        let n_tiles = target_cfg.unpadded_vocab.div_ceil(512);
        let mut vocab_ids_gpu = OpsBuffer::new(gpu, vocab_ids.len() * 4, true)?;
        vocab_ids_gpu.as_mut_slice::<u32>(vocab_ids.len()).copy_from_slice(&vocab_ids);
        Ok(Self {
            hidden, inter, nq, nk, hd, eps, rope_theta, tap_visits,
            mix_buf, norms_buf, rec_norm_scaled, step_bias, norm_weight, layers,
            tap_cap,
            taps: [
                OpsBuffer::new(gpu, tap_cap * hidden * 4, false)?,
                OpsBuffer::new(gpu, tap_cap * hidden * 4, false)?,
                OpsBuffer::new(gpu, tap_cap * hidden * 4, false)?,
                OpsBuffer::new(gpu, tap_cap * hidden * 4, false)?,
            ],
            mix_out: OpsBuffer::new(gpu, 4 * tap_cap * hidden * 4, false)?,
            ctx_k: OpsBuffer::new(gpu, tap_cap * kv_dim * 4, false)?,
            ctx_v: OpsBuffer::new(gpu, tap_cap * kv_dim * 4, false)?,
            emb_in: OpsBuffer::new(gpu, hidden * 4, true)?,
            h_cur: OpsBuffer::new(gpu, hidden * 4, false)?,
            rec_cur: OpsBuffer::new(gpu, hidden * 4, false)?,
            x_norm: OpsBuffer::new(gpu, hidden * 4, false)?,
            x_rot: OpsBuffer::new(gpu, hidden * 4, false)?,
            q: OpsBuffer::new(gpu, q_dim * 4, false)?,
            k: OpsBuffer::new(gpu, kv_dim * 4, false)?,
            v: OpsBuffer::new(gpu, kv_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, q_dim * 4, false)?,
            o_out: OpsBuffer::new(gpu, hidden * 4, false)?,
            gate: OpsBuffer::new(gpu, inter * 4, false)?,
            up: OpsBuffer::new(gpu, inter * 4, false)?,
            mlp_mid: OpsBuffer::new(gpu, inter * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, hidden * 4, false)?,
            logits: OpsBuffer::new(gpu, (head_n4 + head_n0) * 4, true)?,
            head_t1_out: OpsBuffer::new(gpu, VERIFY_MAX_TOK * head_n4 * 4, false)?,
            head_t2_out: OpsBuffer::new(gpu, VERIFY_MAX_TOK * head_n3 * 4, false)?,
            head_t3_out: OpsBuffer::new(gpu, VERIFY_MAX_TOK * head_nt * 4, false)?,
            head_t0_out: OpsBuffer::new(gpu, VERIFY_MAX_TOK * head_n0 * 4, false)?,
            verify_win_ids: OpsBuffer::new(gpu, VERIFY_MAX_TOK * n_tiles * 4, true)?,
            verify_win_vals: OpsBuffer::new(gpu, VERIFY_MAX_TOK * n_tiles * 4, true)?,
            vocab_ids_gpu,
            proposed_toks: OpsBuffer::new(gpu, VERIFY_MAX_TOK * 4, true)?,
            proposed_probs: OpsBuffer::new(gpu, VERIFY_MAX_TOK * 4, true)?,
            ctx_len: 0,
            _packed: packed,
            _file: file,
        })
    }

    fn ensure_tap_cap(&mut self, gpu: &Linear, count: usize) -> Result<(), String> {
        if count <= self.tap_cap { return Ok(()); }
        let cap = count.next_power_of_two();
        let h = self.hidden;
        let kv_dim = self.nk * self.hd;
        self.taps = [
            OpsBuffer::new(gpu, cap * h * 4, false)?,
            OpsBuffer::new(gpu, cap * h * 4, false)?,
            OpsBuffer::new(gpu, cap * h * 4, false)?,
            OpsBuffer::new(gpu, cap * h * 4, false)?,
        ];
        self.mix_out = OpsBuffer::new(gpu, 4 * cap * h * 4, false)?;
        self.ctx_k = OpsBuffer::new(gpu, cap * kv_dim * 4, false)?;
        self.ctx_v = OpsBuffer::new(gpu, cap * kv_dim * 4, false)?;
        self.tap_cap = cap;
        Ok(())
    }

    fn encode_inject_taps(&mut self, tape: &mut OpsTape, base_pos: usize, keep: usize) {
        if keep == 0 { return; }
        if base_pos + keep > DRAFT_MAX_CTX {
            self.ctx_len = base_pos + keep;
            return;
        }
        let h = self.hidden;
        let kv_dim = self.nk * self.hd;
        tape.n2_draft_tap_mix(
            self.taps[0].as_buf(), self.taps[1].as_buf(), self.taps[2].as_buf(), self.taps[3].as_buf(),
            self.mix_buf.as_buf(), self.norms_buf.as_buf(), self.mix_out.as_buf(),
            keep, h, self.eps,
        );
        let rec_off = (3 * keep + (keep - 1)) * h * 4;
        tape.copy_buf(self.mix_out.at(rec_off), self.rec_cur.as_buf(), h * 4);
        for (il, el) in self.layers.iter().enumerate() {
            let ctx_src = self.mix_out.at(il * keep * h * 4);
            tape.n2_nf4_gemv_draft(ctx_src, el.k_ctx.pay.as_buf(), el.k_ctx.sc.as_buf(), self.ctx_k.as_buf(), keep, kv_dim, h, false);
            tape.n2_nf4_gemv_draft(ctx_src, el.v_ctx.pay.as_buf(), el.v_ctx.sc.as_buf(), self.ctx_v.as_buf(), keep, kv_dim, h, false);
            tape.qk_norm_rope(self.ctx_k.as_buf(), Some(el.k_norm_ctx.as_buf()), keep, self.nk, self.hd, base_pos, self.eps, self.rope_theta);
            let ap = OpsAttnParams {
                count: keep as u32,
                base_pos: base_pos as u32,
                nq: self.nq as u32,
                nk: self.nk as u32,
                head_dim: self.hd as u32,
                kv_cap: el.kv_cap as u32,
                sliding: el.window as u32,
                d_rel: 0,
                rel_extent: 0,
                has_sink: 0,
                has_gate: 0,
                kv_int8: 0,
                scale: (self.hd as f32).sqrt().recip(),
                splits: SPLIT_K_PARTS,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };
            tape.kv_write(self.ctx_k.as_buf(), self.ctx_v.as_buf(), el.k_cache.as_buf(), el.v_cache.as_buf(), None, None, ap);
        }
        self.ctx_len = base_pos + keep;
    }

    fn inject_taps(&mut self, gpu: &Linear, base_pos: usize, keep: usize) -> Result<(), String> {
        if keep == 0 { return Ok(()); }
        let mut tape = OpsTape::default();
        self.encode_inject_taps(&mut tape, base_pos, keep);
        if !tape.is_empty() {
            tape.execute(gpu, &[])?;
        }
        Ok(())
    }
}

fn upload_f32(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut b = OpsBuffer::new(gpu, vals.len().max(1) * 4, true)?;
    b.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(b)
}

fn f16_bytes_to_f32_buf(gpu: &Linear, raw: &[u8]) -> Result<OpsBuffer, String> {
    let n = raw.len() / 2;
    let mut b = OpsBuffer::new(gpu, n.max(1) * 4, true)?;
    let dst = b.as_mut_slice::<f32>(n);
    for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
        *d = f16::from_le_bytes([c[0], c[1]]).to_f32();
    }
    Ok(b)
}

/// Zero-copy Metal view of an immutable slice inside `Neutrino2File::mmap`.
struct ZcBuf {
    ptr: *mut std::ffi::c_void,
    off: usize,
}

impl ZcBuf {
    fn as_buf(&self) -> OpsBuf {
        OpsBuf::from_raw(self.ptr, self.off as u64)
    }
}

fn wrap_zc(
    file: &Neutrino2File,
    gpu: &Linear,
    packed_pool: &mut Vec<Packed>,
    name: &str,
) -> Result<ZcBuf, String> {
    let raw = file.slice(name)?;
    // SAFETY: `file` outlives `packed_pool` because `_packed` is declared before `_file`.
    let p = unsafe { gpu.wrap_readonly(raw) }
        .ok_or_else(|| format!("neutrino2: wrap_readonly failed for {name} ({} B)", raw.len()))?;
    let ptr = p.handle.as_ptr();
    let off = p.offset;
    packed_pool.push(p);
    Ok(ZcBuf { ptr, off })
}

#[derive(Clone, Debug)]
struct N2Config {
    hidden: usize,
    num_layers: usize,
    vocab: usize,
    unpadded_vocab: usize,
    final_logit_softcap: f32,
    eps: f32,
    use_value_norm: bool,
    nq: usize,
    nk: usize,
    hd: usize,
    sliding_window: usize,
    d_rel: usize,
    rel_extent: usize,
    local_layers: HashSet<usize>,
    log_scaling_floor: f32,
    log_scaling_alpha: f32,
    qk_l2_clip: f32,
    rel_l2_clip: f32,
    layers_per_block: usize,
    attn_res_norm_values: bool,
    n_experts: usize,
    top_k: usize,
    inter: usize,
    gate_softcap: f32,
    up_softcap: f32,
    route_scale: f32,
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    layer_indices: Vec<usize>,
    max_pos: usize,
}

impl N2Config {
    fn from_value(cfg: &Value) -> Result<Self, String> {
        let t = cfg.get("text_config").filter(|v| v.is_object()).unwrap_or(cfg);
        let req = |k: &str| t.get(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| format!("neutrino2 missing {k}"));
        let opt_u = |k: &str, d: usize| t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        let opt_f = |k: &str, d: f32| t.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32);
        let hidden = req("hidden_size")?;
        let num_layers = req("num_hidden_layers")?;
        let vocab = req("vocab_size")?;
        let unpadded_vocab = opt_u("unpadded_vocab_size", vocab).min(vocab);
        let nq = req("num_attention_heads")?;
        let nk = req("num_key_value_heads")?;
        let hd = opt_u("head_dim", hidden / nq.max(1));
        let mut local_layers = HashSet::new();
        if let Some(arr) = t.get("local_layer_ids").and_then(Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_u64() { local_layers.insert(id as usize); }
            }
        }
        let lc = &t["loop_config"];
        let core_start = lc.get("core_start").and_then(Value::as_u64).unwrap_or(6) as usize;
        let core_end = lc.get("core_end").and_then(Value::as_u64).unwrap_or(18) as usize;
        let num_passes = lc.get("num_passes").and_then(Value::as_u64).unwrap_or(3) as usize;
        let gate_rank = lc.get("gate_rank").and_then(Value::as_u64).unwrap_or(64) as usize;
        let mut layer_indices = Vec::new();
        for i in 0..core_start { layer_indices.push(i); }
        for _ in 0..num_passes {
            for i in core_start..core_end { layer_indices.push(i); }
        }
        for i in core_end..num_layers { layer_indices.push(i); }
        Ok(Self {
            hidden,
            num_layers,
            vocab,
            unpadded_vocab,
            final_logit_softcap: opt_f("final_logit_softcapping", 30.0),
            eps: opt_f("rms_norm_eps", 1e-6),
            use_value_norm: t.get("use_value_norm_no_gamma").and_then(Value::as_bool).unwrap_or(true),
            nq, nk, hd,
            sliding_window: opt_u("sliding_window_size", 1024),
            d_rel: opt_u("d_rel", 16),
            rel_extent: opt_u("rel_extent", 1024),
            local_layers,
            log_scaling_floor: opt_f("log_scaling_n_floor", 8192.0),
            log_scaling_alpha: opt_f("log_scaling_alpha", 0.1),
            qk_l2_clip: opt_f("qk_l2_clip_threshold", 22.627417),
            rel_l2_clip: opt_f("rel_l2_clip_threshold", 8.0),
            layers_per_block: opt_u("n_layers_per_attn_res_block", 6),
            attn_res_norm_values: t.get("attn_res_normalize_values").and_then(Value::as_bool).unwrap_or(true),
            n_experts: opt_u("n_routed_experts", 128),
            top_k: opt_u("num_experts_per_tok", 8),
            inter: opt_u("intermediate_size", 1152),
            gate_softcap: opt_f("mlp_gate_softcap", 4.0),
            up_softcap: opt_f("mlp_up_softcap", 25.0),
            route_scale: opt_f("route_scale", 8.0),
            core_start, core_end, num_passes, gate_rank,
            layer_indices,
            max_pos: opt_u("model_max_length", 131_072).min(131_072),
        })
    }

    fn is_sliding(&self, li: usize) -> bool {
        self.local_layers.contains(&li)
    }
}

struct N2NfMat {
    bits: u32,
    pay: ZcBuf,
    sc: ZcBuf,
    eora_a: Option<OpsBuffer>, // [out_dim, rank] f32
    eora_b: Option<OpsBuffer>, // [rank, in_dim] f32
    eora_rank: usize,
}

struct N2Ctrl {
    down: ZcBuf,   // [64, 4608] f16
    forget: ZcBuf, // [2304, 64] f16
    gain: ZcBuf,   // [2304, 64] f16
}

enum N2KvConv {
    Static { k_w: OpsBuffer, v_w: OpsBuffer },
    Dynamic { k_static: OpsBuffer, k_proj: OpsBuffer, v_static: OpsBuffer, v_proj: OpsBuffer },
}

struct N2Layer {
    is_sliding: bool,
    is_block_boundary: bool,
    sliding: usize,
    rel_extent: usize,
    attn_res_q: Option<OpsBuffer>,
    mlp_res_q: OpsBuffer,
    input_norm: Option<OpsBuffer>,
    q_norm: Option<OpsBuffer>,
    k_norm: Option<OpsBuffer>,
    v_norm: Option<OpsBuffer>,
    post_attn_norm: OpsBuffer,
    // Rotations
    sg_attn: ZcBuf,
    q_attn: ZcBuf,
    sg_o: ZcBuf,
    q_o: ZcBuf,
    sg_gu: ZcBuf,
    q_gu: ZcBuf,
    sg_dn: ZcBuf,
    q_dn: ZcBuf,
    // Attention NF4/NF5 matrices
    q_proj: N2NfMat,
    k_proj: N2NfMat,
    v_proj: N2NfMat,
    r_proj: N2NfMat,
    o_proj: N2NfMat,
    gate_proj: N2NfMat,
    sink_proj: OpsBuffer, // f16 [24, 2304]
    q_scale: OpsBuffer,
    rel_scale: OpsBuffer,
    rel_proj: OpsBuffer,
    kv_conv: N2KvConv,
    attn_sconv_w: OpsBuffer,
    mlp_sconv_w: OpsBuffer,
    router_proj: ZcBuf, // f16 [128, 2304]
    router_bias: OpsBuffer,
    controllers: Option<[N2Ctrl; 4]>,
    // Trellis MoE
    gu_pay: ZcBuf,
    gu_al: ZcBuf,
    dn_pay: ZcBuf,
    dn_al: ZcBuf,
    moe_meta: ZcBuf,
    // Optional WSP adapter on o_proj
    wsp_o: Option<(OpsBuffer, OpsBuffer, usize, f32)>,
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

struct VisitCache {
    is_sliding: bool,
    nk: usize,
    hd: usize,
    kv_mode: u32,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
    k_scales: Option<OpsBuffer>,
    v_scales: Option<OpsBuffer>,
    convs: [OpsBuffer; 4],
    conv_hists: Option<[OpsBuffer; 4]>,
}

impl VisitCache {
    fn new(gpu: &Linear, hidden: usize, nk: usize, hd: usize, sliding: usize, kv_mode: u32) -> Result<Self, String> {
        if kv_mode >= 2 && !hd.is_multiple_of(32) {
            return Err(format!("neutrino2: quantized KV mode {kv_mode} requires head_dim % 32 == 0, got {hd}"));
        }
        let is_sliding = sliding > 0;
        let kv_cap = if is_sliding { (sliding + PREFILL_CHUNK).next_power_of_two() } else { 256 };
        let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = kv_slot_bytes(nk, hd, kv_mode);
        let k_cache = OpsBuffer::new(gpu, kv_cap * k_slot_kv, false)?;
        let v_cache = OpsBuffer::new(gpu, kv_cap * v_slot_kv, false)?;
        let (k_scales, v_scales) = if k_slot_sc > 0 {
            (Some(OpsBuffer::new(gpu, kv_cap * k_slot_sc, false)?), Some(OpsBuffer::new(gpu, kv_cap * v_slot_sc, false)?))
        } else {
            (None, None)
        };
        let kv_cb = 3 * nk * hd * 4;
        let h_cb = 3 * hidden * 4;
        Ok(Self {
            is_sliding, nk, hd, kv_mode, kv_cap, k_cache, v_cache, k_scales, v_scales,
            convs: [
                OpsBuffer::new(gpu, kv_cb, false)?,
                OpsBuffer::new(gpu, kv_cb, false)?,
                OpsBuffer::new(gpu, h_cb, false)?,
                OpsBuffer::new(gpu, h_cb, false)?,
            ],
            conv_hists: None,
        })
    }

    fn ensure_conv_hists(&mut self, gpu: &Linear, hidden: usize) -> Result<(), String> {
        if self.conv_hists.is_some() { return Ok(()); }
        let kv_hb = (3 + VERIFY_MAX_TOK) * self.nk * self.hd * 4;
        let h_hb = (3 + VERIFY_MAX_TOK) * hidden * 4;
        self.conv_hists = Some([
            OpsBuffer::new(gpu, kv_hb, false)?,
            OpsBuffer::new(gpu, kv_hb, false)?,
            OpsBuffer::new(gpu, h_hb, false)?,
            OpsBuffer::new(gpu, h_hb, false)?,
        ]);
        Ok(())
    }

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_sliding || need_pos <= self.kv_cap { return Ok(()); }
        let mut new_cap = self.kv_cap.max(256);
        while new_cap < need_pos { new_cap *= 2; }
        let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = kv_slot_bytes(self.nk, self.hd, self.kv_mode);
        let new_k = OpsBuffer::new(gpu, new_cap * k_slot_kv, false)?;
        let new_v = OpsBuffer::new(gpu, new_cap * v_slot_kv, false)?;
        let mut tape = OpsTape::default();
        if used_pos > 0 {
            tape.copy_buf(self.k_cache.as_buf(), new_k.as_buf(), used_pos * k_slot_kv);
            tape.copy_buf(self.v_cache.as_buf(), new_v.as_buf(), used_pos * v_slot_kv);
        }
        let (new_ks, new_vs) = if k_slot_sc > 0 {
            let nks = OpsBuffer::new(gpu, new_cap * k_slot_sc, false)?;
            let nvs = OpsBuffer::new(gpu, new_cap * v_slot_sc, false)?;
            if used_pos > 0 {
                tape.copy_buf(self.k_scales.as_ref().unwrap().as_buf(), nks.as_buf(), used_pos * k_slot_sc);
                tape.copy_buf(self.v_scales.as_ref().unwrap().as_buf(), nvs.as_buf(), used_pos * v_slot_sc);
            }
            (Some(nks), Some(nvs))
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
}

struct N2Scratch {
    cap: usize,
    x_cur: OpsBuffer,
    x_rot: OpsBuffer,
    x_norm: [OpsBuffer; 3],
    mixed: OpsBuffer,
    q_in: OpsBuffer,
    k_in: OpsBuffer,
    v_in: OpsBuffer,
    attn_q: OpsBuffer,
    attn_k: OpsBuffer,
    attn_v: OpsBuffer,
    attn_k_conv: OpsBuffer,
    attn_v_conv: OpsBuffer,
    attn_r: OpsBuffer,
    attn_gate: OpsBuffer,
    attn_sink: OpsBuffer,
    attn_out: OpsBuffer,
    attn_out_rot: OpsBuffer,
    attn_proj_out: OpsBuffer,
    dyn_kw: OpsBuffer,
    dyn_vw: OpsBuffer,
    part_splits: usize,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    resid: OpsBuffer,
    mlp_in: OpsBuffer,
    mlp_rot: OpsBuffer,
    mlp_out: OpsBuffer,
    blocks: OpsBuffer,
    prelude_x: OpsBuffer,
    bank: OpsBuffer,
    messages: OpsBuffer,
    msg_hid: [OpsBuffer; 3],
    route_logits: OpsBuffer,
    top_ids: OpsBuffer,
    top_wts: OpsBuffer,
    moe_mid: OpsBuffer,
    moe_mid_rot: OpsBuffer,
    logits_sorted: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
}

impl N2Scratch {
    fn new(gpu: &Linear, cfg: &N2Config, cap: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.hd;
        let kv_dim = cfg.nk * cfg.hd;
        let max_blocks = (cfg.num_layers / cfg.layers_per_block + 4).max(8);
        let n_tiles = cfg.unpadded_vocab.div_ceil(512);
        Ok(Self {
            cap,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_rot: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_norm: [
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
            ],
            mixed: OpsBuffer::new(gpu, 3 * cap * h * 4, false)?,
            q_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            k_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            v_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            attn_q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_k_conv: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v_conv: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_r: OpsBuffer::new(gpu, cap * cfg.nq * cfg.d_rel.max(1) * 4, false)?,
            attn_gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_sink: OpsBuffer::new(gpu, cap * cfg.nq * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_out_rot: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_proj_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            dyn_kw: OpsBuffer::new(gpu, cap * cfg.nk * 4 * 4, false)?,
            dyn_vw: OpsBuffer::new(gpu, cap * cfg.nk * 4 * 4, false)?,
            part_splits: 64,
            part_ml: OpsBuffer::new(gpu, 16 * cfg.nq * 64 * 8, false)?,
            part_o: OpsBuffer::new(gpu, 16 * cfg.nq * 64 * cfg.hd * 4, false)?,
            resid: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_rot: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            blocks: OpsBuffer::new(gpu, max_blocks * cap * h * 4, false)?,
            prelude_x: OpsBuffer::new(gpu, cap * h * 4, false)?,
            bank: OpsBuffer::new(gpu, max_blocks * cap * h * 4, false)?,
            messages: OpsBuffer::new(gpu, 4 * cap * h * 4, false)?,
            msg_hid: [
                OpsBuffer::new(gpu, cap * cfg.gate_rank * 4, false)?,
                OpsBuffer::new(gpu, cap * cfg.gate_rank * 4, false)?,
                OpsBuffer::new(gpu, cap * cfg.gate_rank * 4, false)?,
            ],
            route_logits: OpsBuffer::new(gpu, cap * cfg.n_experts * 4, false)?,
            top_ids: OpsBuffer::new(gpu, cap * cfg.top_k * 4, true)?,
            top_wts: OpsBuffer::new(gpu, cap * cfg.top_k * 4, true)?,
            moe_mid: OpsBuffer::new(gpu, cap * cfg.top_k * cfg.inter * 4, false)?,
            moe_mid_rot: OpsBuffer::new(gpu, cap * cfg.top_k * cfg.inter * 4, false)?,
            logits_sorted: OpsBuffer::new(gpu, cfg.vocab.max(cfg.unpadded_vocab) * 4, false)?,
            logits: OpsBuffer::new(gpu, cfg.vocab.max(cfg.unpadded_vocab) * 4, true)?,
            win_ids: OpsBuffer::new(gpu, n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, n_tiles * 4, true)?,
        })
    }

    fn ensure_part_splits(&mut self, gpu: &Linear, cfg: &N2Config, need: usize) -> Result<(), String> {
        if need <= self.part_splits { return Ok(()); }
        let s = need.next_power_of_two();
        self.part_ml = OpsBuffer::new(gpu, 16 * cfg.nq * s * 8, false)?;
        self.part_o = OpsBuffer::new(gpu, 16 * cfg.nq * s * cfg.hd * 4, false)?;
        self.part_splits = s;
        Ok(())
    }
}

struct N2LoopScratch {
    x_pass2: OpsBuffer,
    logits_mid: OpsBuffer,
    blocks_snap: OpsBuffer,
    convs_snap: Vec<[OpsBuffer; 4]>,
    f1_cpu: Vec<f32>,
    x_mid_cpu: Vec<f32>,
    x_mid: OpsBuffer,
}

impl N2LoopScratch {
    fn new(gpu: &Linear, cfg: &N2Config, visits: &[VisitCache], mode: LoopMode) -> Result<Self, String> {
        let h = cfg.hidden;
        let max_blocks = (cfg.num_layers / cfg.layers_per_block + 4).max(8);
        let convs_snap = if mode == LoopMode::Rk2 {
            visits.iter().map(|vc| {
                let kv_b = 3 * vc.nk * vc.hd * 4;
                let h_b = 3 * h * 4;
                Ok([
                    OpsBuffer::new(gpu, kv_b, false)?,
                    OpsBuffer::new(gpu, kv_b, false)?,
                    OpsBuffer::new(gpu, h_b, false)?,
                    OpsBuffer::new(gpu, h_b, false)?,
                ])
            }).collect::<Result<Vec<_>, String>>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            x_pass2: OpsBuffer::new(gpu, h * 4, true)?,
            logits_mid: OpsBuffer::new(gpu, cfg.vocab.max(cfg.unpadded_vocab) * 4, true)?,
            blocks_snap: OpsBuffer::new(gpu, max_blocks * h * 4, false)?,
            convs_snap,
            f1_cpu: vec![0.0f32; h],
            x_mid_cpu: vec![0.0f32; h],
            x_mid: OpsBuffer::new(gpu, h * 4, true)?,
        })
    }
}

/// CPU 4-tier hybrid embedding table (`q4`, `q3`, `trellis r=7`, `t0 f32`) with inverse rotation.
struct EmbedTable {
    tier_of_tok: Vec<u8>,
    row_of_tok: Vec<u32>,
    embed_q: Vec<f32>,  // [9, 9]
    embed_sg: Vec<f32>, // [2304]
    vlut: Vec<i8>,      // [4096]
    tail_r: usize,
    hidden: usize,
    cache: HashMap<u32, Vec<f32>>,
}

impl EmbedTable {
    fn new(file: &Neutrino2File, hidden: usize) -> Result<Self, String> {
        let tier_of_tok = file.slice("embed.tier_of_tok")?.to_vec();
        let row_of_tok = file.read_u32_vec("embed.row_of_tok")?;
        let embed_q = file.read_f32_vec("embed.Q")?;
        let embed_sg = file.read_f32_vec("embed.sg")?;
        let vlut: Vec<i8> = file.slice("vocab_lut_i8")?.iter().map(|&b| b as i8).collect();
        Ok(Self { tier_of_tok, row_of_tok, embed_q, embed_sg, vlut, tail_r: file.embed_tail_r, hidden, cache: HashMap::new() })
    }

    fn fwht_in_place(v: &mut [f32]) {
        let n = v.len();
        let mut h = 1;
        while h < n {
            let step = h * 2;
            let mut i = 0;
            while i < n {
                for j in 0..h {
                    let a = v[i + j];
                    let b = v[i + j + h];
                    v[i + j] = a + b;
                    v[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        let inv = (n as f32).sqrt().recip();
        for x in v { *x *= inv; }
    }

    fn unrot(&self, row: &[f32]) -> Vec<f32> {
        let (qdim, hdim) = (9usize, self.hidden / 9);
        let mut y = vec![0.0f32; self.hidden];
        for j in 0..qdim {
            for b in 0..hdim {
                let mut acc = 0.0f32;
                for i in 0..qdim {
                    acc += self.embed_q[i * qdim + j] * row[i * hdim + b];
                }
                y[j * hdim + b] = acc;
            }
        }
        for j in 0..qdim {
            Self::fwht_in_place(&mut y[j * hdim..(j + 1) * hdim]);
        }
        for k in 0..self.hidden { y[k] *= self.embed_sg[k]; }
        y
    }

    fn lookup_into(&mut self, file: &Neutrino2File, tok: u32, dst: &mut Vec<f32>) -> Result<(), String> {
        if let Some(cached) = self.cache.get(&tok) {
            dst.extend_from_slice(cached);
            return Ok(());
        }
        let idx = tok as usize;
        if idx >= self.tier_of_tok.len() {
            dst.extend(std::iter::repeat_n(0.0f32, self.hidden));
            return Ok(());
        }
        let tier = self.tier_of_tok[idx];
        let row = self.row_of_tok[idx] as usize;
        let out = match tier {
            0 => {
                let pay = file.slice("embed.q4_q")?;
                let sc = file.slice("embed.q4_sc")?;
                let ng = self.hidden / 128;
                let rb = &pay[row * (self.hidden / 2)..(row + 1) * (self.hidden / 2)];
                let mut tmp = Vec::with_capacity(self.hidden);
                for (k, &b) in rb.iter().enumerate() {
                    let s0 = f16::from_le_bytes([sc[(row * ng + (2 * k) / 128) * 2], sc[(row * ng + (2 * k) / 128) * 2 + 1]]).to_f32();
                    let s1 = f16::from_le_bytes([sc[(row * ng + (2 * k + 1) / 128) * 2], sc[(row * ng + (2 * k + 1) / 128) * 2 + 1]]).to_f32();
                    tmp.push(NF4[(b & 15) as usize] * s0);
                    tmp.push(NF4[(b >> 4) as usize] * s1);
                }
                self.unrot(&tmp)
            }
            1 => {
                let pay = file.slice("embed.q3_q")?;
                let sc = file.slice("embed.q3_sc")?;
                let ng = self.hidden / 128;
                let row_b = self.hidden * 3 / 8;
                let rb = &pay[row * row_b..(row + 1) * row_b];
                let mut tmp = vec![0.0f32; self.hidden];
                let mut bit_pos = 0usize;
                #[expect(clippy::needless_range_loop)]
                for k in 0..self.hidden {
                    let byte_i = bit_pos >> 3;
                    let sh = bit_pos & 7;
                    let w = (rb[byte_i] as u32) | (rb.get(byte_i + 1).copied().unwrap_or(0) as u32) << 8;
                    let code = ((w >> sh) & 7) as usize;
                    let g = k / 128;
                    let s = f16::from_le_bytes([sc[(row * ng + g) * 2], sc[(row * ng + g) * 2 + 1]]).to_f32();
                    tmp[k] = NF3[code] * s;
                    bit_pos += 3;
                }
                self.unrot(&tmp)
            }
            2 => {
                let pay = file.slice("embed.tail_p")?;
                let al_b = file.slice("embed.tail_al")?;
                let al = f16::from_le_bytes([al_b[row * 2], al_b[row * 2 + 1]]).to_f32() / 32.0;
                let n_tiles = self.hidden / 576;
                let tb = 18 * self.tail_r;
                let nbits = 144 * self.tail_r;
                let mut tmp = Vec::with_capacity(self.hidden);
                for ti in 0..n_tiles {
                    let raw = &pay[(row * n_tiles + ti) * tb..(row * n_tiles + ti + 1) * tb];
                    for st_i in 0..144 {
                        let off = (st_i * self.tail_r + self.tail_r + nbits - 16) % nbits;
                        let bi = off >> 3;
                        let sh = off & 7;
                        let val = ((raw[bi] as u32) << 16)
                            | ((raw[(bi + 1) % tb] as u32) << 8)
                            | (raw[(bi + 2) % tb] as u32);
                        let mut m = (val >> (8 - sh)) & 0xFFFF;
                        m ^= m >> 8; m = (m * 0x88B5) & 0xFFFF;
                        m ^= m >> 7; m = (m * 0xDB2D) & 0xFFFF;
                        m ^= m >> 9;
                        let li = (m & 1023) as usize;
                        let rot = ((m >> 14) & 3) as usize;
                        let sgn = (m >> 10) & 15;
                        for j in 0..4 {
                            let mut w = self.vlut[li * 4 + ((j + rot) & 3)] as f32;
                            if ((sgn >> j) & 1) != 0 { w = -w; }
                            tmp.push(w * al);
                        }
                    }
                }
                self.unrot(&tmp)
            }
            3 => {
                let t0 = file.slice("embed.t0_w")?;
                let off = row * self.hidden * 4;
                t0[off..off + self.hidden * 4]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            _ => vec![0.0f32; self.hidden],
        };
        dst.extend_from_slice(&out);
        if self.cache.len() < 4096 {
            self.cache.insert(tok, out);
        }
        Ok(())
    }
}

struct PendingPostVerify {
    keep: usize,
    count: usize,
    base_pos: usize,
}

pub(crate) struct Neutrino2 {
    cfg: N2Config,
    infer_loop: InferLoopConfig,
    loop_bufs: Option<N2LoopScratch>,
    kv_mode: u32,
    limit: usize,
    has_mtp: bool,
    draft_min_prob: f32,
    moe_top_p: f32,
    embed_norm: OpsBuffer,
    final_res_q: OpsBuffer,
    final_norm: OpsBuffer,
    exp_lut: ZcBuf,
    vocab_lut: ZcBuf,
    emb_tier_of_tok: ZcBuf,
    emb_row_of_tok: ZcBuf,
    emb_q4_q: ZcBuf,
    emb_q4_sc: ZcBuf,
    emb_q3_q: ZcBuf,
    emb_q3_sc: ZcBuf,
    emb_t0_w: ZcBuf,
    emb_sg: ZcBuf,
    emb_q: ZcBuf,
    head_sg: ZcBuf,
    head_q: ZcBuf,
    head_t1_pay: ZcBuf,
    head_t1_sc: ZcBuf,
    head_t2_pay: ZcBuf,
    head_t2_sc: ZcBuf,
    head_t3_pay: ZcBuf,
    head_t3_al: ZcBuf,
    head_t0_w: ZcBuf,
    head_inv_perm: ZcBuf,
    head_n4: usize,
    head_n3: usize,
    head_nt: usize,
    head_n0: usize,
    message_queries: Vec<OpsBuffer>,
    layers: Vec<N2Layer>,
    visits: Vec<VisitCache>,
    scratch: N2Scratch,
    embed: EmbedTable,
    emb_scratch: Vec<f32>,
    draft: Option<Neutrino2Draft>,
    conv_restore_tbl: Option<OpsBuffer>,
    pending_post: Option<PendingPostVerify>,
    tape: OpsTape,
    // Declared BEFORE `_file` so every zero-copy MTLBuffer drops before munmap!
    _packed: Vec<Packed>,
    _file: Arc<Neutrino2File>,
}

impl Neutrino2 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let file = c.neutrino2_file().ok_or("neutrino2: checkpoint is not FV51MAC1")?;
        let cfg = N2Config::from_value(&file.config)?;
        let gpu = c.gpu()?;
        let kv_mode = match c.kv_cache() {
            KvCacheMode::Qjl2 => 5u32,
            KvCacheMode::Polar3 => 4u32,
            KvCacheMode::Turbo3 => 3u32,
            KvCacheMode::Int4 => 2u32,
            KvCacheMode::Int8 => 1u32,
            _ => 0u32,
        };
        let mut packed = Vec::with_capacity(512);

        let embed_norm = upload_f32(gpu, &file.read_f32_vec("side.embed_tokens.embed_norm.weight")?)?;
        let final_res_q = upload_f32(gpu, &file.read_f32_vec("side.final_input.query")?)?;
        let final_norm = upload_f32(gpu, &file.read_f32_vec("side.norm.weight")?)?;
        let exp_lut = wrap_zc(&file, gpu, &mut packed, "exp_lut_i8")?;
        let vocab_lut = wrap_zc(&file, gpu, &mut packed, "vocab_lut_i8")?;
        let emb_tier_of_tok = wrap_zc(&file, gpu, &mut packed, "embed.tier_of_tok")?;
        let emb_row_of_tok = wrap_zc(&file, gpu, &mut packed, "embed.row_of_tok")?;
        let emb_q4_q = wrap_zc(&file, gpu, &mut packed, "embed.q4_q")?;
        let emb_q4_sc = wrap_zc(&file, gpu, &mut packed, "embed.q4_sc")?;
        let emb_q3_q = wrap_zc(&file, gpu, &mut packed, "embed.q3_q")?;
        let emb_q3_sc = wrap_zc(&file, gpu, &mut packed, "embed.q3_sc")?;
        let emb_t0_w = wrap_zc(&file, gpu, &mut packed, "embed.t0_w")?;
        let emb_sg = wrap_zc(&file, gpu, &mut packed, "embed.sg")?;
        let emb_q = wrap_zc(&file, gpu, &mut packed, "embed.Q")?;
        let head_sg = wrap_zc(&file, gpu, &mut packed, "head.sg")?;
        let head_q = wrap_zc(&file, gpu, &mut packed, "head.Q")?;
        let head_t1_pay = wrap_zc(&file, gpu, &mut packed, "head.t1_pay")?;
        let head_t1_sc = wrap_zc(&file, gpu, &mut packed, "head.t1_sc")?;
        let head_t2_pay = wrap_zc(&file, gpu, &mut packed, "head.t2_pay")?;
        let head_t2_sc = wrap_zc(&file, gpu, &mut packed, "head.t2_sc")?;
        let head_t3_pay = wrap_zc(&file, gpu, &mut packed, "head.t3_pay")?;
        let head_t3_al = wrap_zc(&file, gpu, &mut packed, "head.t3_al")?;
        let head_t0_w = wrap_zc(&file, gpu, &mut packed, "head.t0_w")?;
        let head_inv_perm = wrap_zc(&file, gpu, &mut packed, "head.inv_perm")?;

        let all_mq = file.read_f32_vec("side.message_input.query")?;
        let core_len = cfg.core_end - cfg.core_start;
        let per_layer_mq = 4 * cfg.hidden;
        let mut message_queries = Vec::with_capacity(core_len);
        for i in 0..core_len {
            message_queries.push(upload_f32(gpu, &all_mq[i * per_layer_mq..(i + 1) * per_layer_mq])?);
        }
        let all_rbias = file.read_f32_vec("router_bias")?;

        let load_nf = |file: &Neutrino2File, packed: &mut Vec<Packed>, li: usize, tag: &str| -> Result<N2NfMat, String> {
            let pfx = format!("L{li:02}.attn.{tag}");
            let bits = file.attn_bits.get(&format!("L{li:02}.{tag}")).copied().unwrap_or(4);
            let pay = wrap_zc(file, gpu, packed, &format!("{pfx}.pay"))?;
            let sc = wrap_zc(file, gpu, packed, &format!("{pfx}.sc"))?;
            let ea_name = format!("{pfx}.eora_A");
            let eb_name = format!("{pfx}.eora_B");
            let (eora_a, eora_b, eora_rank) = if file.has(&ea_name) && file.has(&eb_name) {
                let ea_raw = file.slice(&ea_name)?;
                let eb_raw = file.slice(&eb_name)?;
                let rank = file.entries[&eb_name]._shape.first().copied().unwrap_or(32);
                (Some(f16_bytes_to_f32_buf(gpu, ea_raw)?), Some(f16_bytes_to_f32_buf(gpu, eb_raw)?), rank)
            } else {
                (None, None, 0)
            };
            Ok(N2NfMat { bits, pay, sc, eora_a, eora_b, eora_rank })
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let sp = format!("side.layers.{i}");
            let lp = format!("L{i:02}");
            let is_sliding = cfg.is_sliding(i);
            let is_block_boundary = (i % cfg.layers_per_block) == 0;
            let sliding = if is_sliding { cfg.sliding_window } else { 0 };
            let rel_extent = if sliding > 0 { sliding } else { cfg.rel_extent };

            let attn_res_q = if i > 0 {
                Some(upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.attention_input.query"))?)?)
            } else {
                None
            };
            let mlp_res_q = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.mlp_input.query"))?)?;
            let (input_norm, q_norm, k_norm, v_norm) = if is_sliding {
                (Some(upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.input_layernorm.weight"))?)?), None, None, None)
            } else {
                (
                    None,
                    Some(upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.q_input_layernorm.weight"))?)?),
                    Some(upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.k_input_layernorm.weight"))?)?),
                    Some(upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.v_input_layernorm.weight"))?)?),
                )
            };
            let post_attn_norm = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.post_attention_layernorm.weight"))?)?;
            let q_scale = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.q_proj.norm.scale"))?)?;
            let rel_scale = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.relative_position_bias.norm.scale"))?)?;
            let rel_proj = {
                let raw = file.read_f32_vec(&format!("{sp}.self_attn.relative_position_bias.proj"))?;
                let mut trans = vec![0.0f32; raw.len()];
                for rd in 0..cfg.d_rel {
                    for dist in 0..rel_extent {
                        trans[dist * cfg.d_rel + rd] = raw[rd * rel_extent + dist];
                    }
                }
                upload_f32(gpu, &trans)?
            };
            let sink_proj = file.f32_to_f16_buf(gpu, &format!("{sp}.self_attn.sink_proj.weight"))?;
            let kv_conv = if is_sliding {
                N2KvConv::Static {
                    k_w: upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.k_proj.sconv.conv1d.weight"))?)?,
                    v_w: upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.v_proj.sconv.conv1d.weight"))?)?,
                }
            } else {
                N2KvConv::Dynamic {
                    k_static: upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.k_proj.sconv.static_weight"))?)?,
                    k_proj: file.f32_to_f16_buf(gpu, &format!("{sp}.self_attn.k_proj.sconv.weight_proj.weight"))?,
                    v_static: upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.self_attn.v_proj.sconv.static_weight"))?)?,
                    v_proj: file.f32_to_f16_buf(gpu, &format!("{sp}.self_attn.v_proj.sconv.weight_proj.weight"))?,
                }
            };
            let attn_sconv_w = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.post_attention_convolution.conv1d.weight"))?)?;
            let mlp_sconv_w = upload_f32(gpu, &file.read_f32_vec(&format!("{sp}.post_mlp_convolution.conv1d.weight"))?)?;
            let router_proj = wrap_zc(&file, gpu, &mut packed, &format!("{sp}.mlp.gate.weight"))?;
            let router_bias = upload_f32(gpu, &all_rbias[i * cfg.n_experts..(i + 1) * cfg.n_experts])?;
            let controllers = if i >= cfg.core_start && i < cfg.core_end {
                let mut v = Vec::with_capacity(4);
                for cname in ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"] {
                    v.push(N2Ctrl {
                        down: wrap_zc(&file, gpu, &mut packed, &format!("{sp}.{cname}.down_proj.weight"))?,
                        forget: wrap_zc(&file, gpu, &mut packed, &format!("{sp}.{cname}.forget_gate_proj.weight"))?,
                        gain: wrap_zc(&file, gpu, &mut packed, &format!("{sp}.{cname}.message_gate_proj.weight"))?,
                    });
                }
                let [a, k, vv, m] = v.try_into().ok().unwrap();
                Some([a, k, vv, m])
            } else {
                None
            };
            let wsp_o = c.wsp_adapter().and_then(|ad| {
                ad.for_layer(i, &["attn.wo_ud", "self_attn.o_proj", "o_proj"]).and_then(|la| {
                    let q_dim = cfg.nq * cfg.hd;
                    (la.in_dim == q_dim && la.out_dim == cfg.hidden)
                        .then(|| Ok::<_, String>((upload_f32(gpu, &la.a)?, upload_f32(gpu, &la.b)?, la.rank, ad.scale)))
                        .transpose()
                        .ok()
                        .flatten()
                })
            });

            layers.push(N2Layer {
                is_sliding, is_block_boundary, sliding, rel_extent,
                attn_res_q, mlp_res_q, input_norm, q_norm, k_norm, v_norm, post_attn_norm,
                sg_attn: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.sg.attn_in"))?,
                q_attn: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.Q.attn_in"))?,
                sg_o: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.sg.o_in"))?,
                q_o: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.Q.o_in"))?,
                sg_gu: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.sg.gu"))?,
                q_gu: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.Q.gu"))?,
                sg_dn: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.sg.dn"))?,
                q_dn: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.Q.dn"))?,
                q_proj: load_nf(&file, &mut packed, i, "q")?,
                k_proj: load_nf(&file, &mut packed, i, "k")?,
                v_proj: load_nf(&file, &mut packed, i, "v")?,
                r_proj: load_nf(&file, &mut packed, i, "rel")?,
                o_proj: load_nf(&file, &mut packed, i, "o")?,
                gate_proj: load_nf(&file, &mut packed, i, "og")?,
                sink_proj, q_scale, rel_scale, rel_proj, kv_conv, attn_sconv_w, mlp_sconv_w,
                router_proj, router_bias, controllers,
                gu_pay: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.moe.gu_pay"))?,
                gu_al: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.moe.gu_al"))?,
                dn_pay: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.moe.dn_pay"))?,
                dn_al: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.moe.dn_al"))?,
                moe_meta: wrap_zc(&file, gpu, &mut packed, &format!("{lp}.moe.meta"))?,
                wsp_o,
            });
        }

        let mut visits = Vec::with_capacity(cfg.layer_indices.len());
        for &li in &cfg.layer_indices {
            visits.push(VisitCache::new(gpu, cfg.hidden, cfg.nk, cfg.hd, layers[li].sliding, kv_mode)?);
        }
        {
            let refs: Vec<&OpsBuffer> = visits.iter().flat_map(|v| v.convs.iter()).collect();
            OpsBuffer::zero_many(gpu, &refs);
        }
        let scratch = N2Scratch::new(gpu, &cfg, 1)?;
        let embed = EmbedTable::new(&file, cfg.hidden)?;
        let infer_loop = c.loop_config();
        let loop_bufs = if infer_loop.mode != LoopMode::Off {
            Some(N2LoopScratch::new(gpu, &cfg, &visits, infer_loop.mode)?)
        } else {
            None
        };
        let head_n4 = file.head_n4;
        let head_n3 = file.head_n3;
        let head_nt = file.head_nt;
        let head_n0 = file.head_n0;
        let limit = cfg.max_pos;

        let mut temperature = c.global_temperature();
        temperature.auto &= cfg.log_scaling_floor <= 0.;
        Ok(Self {
            cfg, infer_loop, loop_bufs, kv_mode, limit,
            has_mtp: c.has_neutrino2_mtp(),
            draft_min_prob: c.draft_min_prob(),
            moe_top_p: c.moe_top_p(),
            embed_norm, final_res_q, final_norm,
            exp_lut, vocab_lut,
            emb_tier_of_tok, emb_row_of_tok, emb_q4_q, emb_q4_sc, emb_q3_q, emb_q3_sc, emb_t0_w, emb_sg, emb_q,
            head_sg, head_q,
            head_t1_pay, head_t1_sc, head_t2_pay, head_t2_sc,
            head_t3_pay, head_t3_al, head_t0_w, head_inv_perm,
            head_n4, head_n3, head_nt, head_n0,
            message_queries, layers, visits, scratch,
            embed, emb_scratch: Vec::new(), draft: None, conv_restore_tbl: None, pending_post: None, tape: OpsTape::with_temperature(temperature),
            _packed: packed, _file: file,
        })
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.has_mtp
    }

    pub(crate) fn enable_mtp(&mut self, c: &Checkpoint) -> Result<(), String> {
        if self.draft.is_some() {
            return Ok(());
        }
        let Some(path) = c.mtp_path() else {
            return Ok(());
        };
        let gpu = c.gpu()?;
        let d = Neutrino2Draft::open(path, gpu, &self.cfg, self.head_n4, self.head_n3, self.head_nt, self.head_n0)?;
        for vc in &mut self.visits {
            vc.ensure_conv_hists(gpu, self.cfg.hidden)?;
        }
        if self.conv_restore_tbl.is_none() {
            let h4 = (self.cfg.hidden >> 2) as u32;
            let mut tbl = OpsBuffer::new(
                gpu,
                (self.visits.len() * 4).max(1) * std::mem::size_of::<OpsConvRestoreItem>(),
                true,
            )?;
            {
                let items = tbl.as_mut_slice::<OpsConvRestoreItem>(self.visits.len() * 4);
                for (i, vc) in self.visits.iter().enumerate() {
                    let ch = vc.conv_hists.as_ref().unwrap();
                    let kv4 = ((vc.nk * vc.hd) >> 2) as u32;
                    items[i * 4] = OpsConvRestoreItem {
                        state_addr: vc.convs[0].gpu_address(),
                        hist_addr: ch[0].gpu_address(),
                        ch4: kv4,
                        pad: 0,
                    };
                    items[i * 4 + 1] = OpsConvRestoreItem {
                        state_addr: vc.convs[1].gpu_address(),
                        hist_addr: ch[1].gpu_address(),
                        ch4: kv4,
                        pad: 0,
                    };
                    items[i * 4 + 2] = OpsConvRestoreItem {
                        state_addr: vc.convs[2].gpu_address(),
                        hist_addr: ch[2].gpu_address(),
                        ch4: h4,
                        pad: 0,
                    };
                    items[i * 4 + 3] = OpsConvRestoreItem {
                        state_addr: vc.convs[3].gpu_address(),
                        hist_addr: ch[3].gpu_address(),
                        ch4: h4,
                        pad: 0,
                    };
                }
            }
            self.conv_restore_tbl = Some(tbl);
        }
        self.draft = Some(d);
        Ok(())
    }

    fn encode_pending_post(&mut self, tape: &mut OpsTape) {
        let Some(p) = self.pending_post.take() else { return; };
        if p.keep < p.count {
            if let Some(tbl) = &self.conv_restore_tbl {
                let mut max_ch = self.cfg.hidden;
                let mut res: Vec<OpsBuf> = Vec::with_capacity(self.visits.len() * 8);
                for vc in &self.visits {
                    if let Some(ch) = &vc.conv_hists {
                        max_ch = max_ch.max(vc.nk * vc.hd);
                        for k in 0..4 {
                            res.push(vc.convs[k].as_buf());
                            res.push(ch[k].as_buf());
                        }
                    }
                }
                let rows = [p.keep as u8, (p.keep + 1) as u8, (p.keep + 2) as u8];
                tape.conv_hist_restore_batch(tbl.as_buf(), self.visits.len() * 4, max_ch, rows, &res);
            } else {
                let h = self.cfg.hidden;
                let kv_dim = self.cfg.nk * self.cfg.hd;
                for vc in &self.visits {
                    if let Some(hists) = &vc.conv_hists {
                        tape.conv_hist(vc.convs[0].as_buf(), None, hists[0].as_buf(), p.keep, kv_dim, true);
                        tape.conv_hist(vc.convs[1].as_buf(), None, hists[1].as_buf(), p.keep, kv_dim, true);
                        tape.conv_hist(vc.convs[2].as_buf(), None, hists[2].as_buf(), p.keep, h, true);
                        tape.conv_hist(vc.convs[3].as_buf(), None, hists[3].as_buf(), p.keep, h, true);
                    }
                }
            }
        }
        if let Some(draft) = self.draft.as_mut() {
            if p.base_pos < DRAFT_MAX_CTX {
                draft.encode_inject_taps(tape, p.base_pos, p.keep);
            }
        }
    }

    fn flush_pending_post(&mut self, gpu: &Linear) -> Result<(), String> {
        if self.pending_post.is_none() { return Ok(()); }
        let mut tape = OpsTape::default();
        self.encode_pending_post(&mut tape);
        if !tape.is_empty() {
            tape.execute(gpu, &[])?;
        }
        Ok(())
    }

    pub(crate) fn propose_mtp(&mut self, c: &Checkpoint, anchor_token: u32, max_drafts: usize) -> Result<Vec<u32>, String> {
        if max_drafts == 0 || self.draft.is_none() { return Ok(Vec::new()); }
        let gpu = c.gpu()?;
        let eff_ctx = self.pending_post.as_ref()
            .filter(|p| p.base_pos < DRAFT_MAX_CTX)
            .map_or_else(|| self.draft.as_ref().unwrap().ctx_len, |p| p.base_pos + p.keep);
        if eff_ctx == 0 || eff_ctx >= DRAFT_MAX_CTX {
            self.flush_pending_post(gpu)?;
            return Ok(Vec::new());
        }
        let max_drafts = max_drafts.min(VERIFY_MAX_TOK);
        let need_splits = (eff_ctx + max_drafts).div_ceil(128).max(4);
        self.scratch.ensure_part_splits(gpu, &self.cfg, need_splits)?;

        // Rare Tier-2 anchor fallback (not in FEAG3M01 hot vocab): flush pending post first.
        let anchor_is_tier2 = self.embed.tier_of_tok.get(anchor_token as usize).copied() == Some(2);
        let mut tape = OpsTape::default();
        if anchor_is_tier2 {
            self.flush_pending_post(gpu)?;
        } else {
            // Fuse deferred conv_hist rollback + tap injection directly into the draft rollout CB (#6)!
            self.encode_pending_post(&mut tape);
        }

        let draft = self.draft.as_mut().unwrap();
        let h = draft.hidden;
        let q_dim = draft.nq * draft.hd;
        let kv_dim = draft.nk * draft.hd;
        let inter = draft.inter;
        let eps = draft.eps;
        let scale = (draft.hd as f32).sqrt().recip();
        let n_draft_vocab = self.head_n4 + self.head_n0;
        let compute_prob = self.draft_min_prob > 0.0;
        let base_ctx = draft.ctx_len;

        if anchor_is_tier2 {
            self.emb_scratch.clear();
            self.emb_scratch.reserve(h);
            self.embed.lookup_into(&self._file, anchor_token, &mut self.emb_scratch)?;
            draft.emb_in.as_mut_slice::<f32>(h).copy_from_slice(&self.emb_scratch);
        }

        for step in 0..max_drafts {
            let pos = base_ctx + step;
            if step == 0 && anchor_is_tier2 {
                tape.rms_norm(draft.emb_in.as_buf(), None, Some(self.embed_norm.as_buf()), draft.h_cur.as_buf(), 1, h, eps, 0.0);
                tape.add_resid(draft.h_cur.as_buf(), draft.step_bias.as_buf(), h);
                tape.add_resid(draft.h_cur.as_buf(), draft.rec_cur.as_buf(), h);
            } else {
                tape.n2_draft_embed_norm(
                    draft.proposed_toks.as_buf(),
                    self.emb_tier_of_tok.as_buf(),
                    self.emb_row_of_tok.as_buf(),
                    self.emb_q4_q.as_buf(), self.emb_q4_sc.as_buf(),
                    self.emb_q3_q.as_buf(), self.emb_q3_sc.as_buf(),
                    self.emb_t0_w.as_buf(),
                    self.emb_sg.as_buf(), self.emb_q.as_buf(),
                    self.embed_norm.as_buf(), draft.step_bias.as_buf(),
                    draft.rec_cur.as_buf(), draft.h_cur.as_buf(),
                    h, step.saturating_sub(1), anchor_token, step == 0, eps,
                );
            }
            for el in &draft.layers {
                tape.rms_norm(draft.h_cur.as_buf(), None, Some(el.in_norm.as_buf()), draft.x_norm.as_buf(), 1, h, eps, 0.0);
                tape.n2_nf4_gemv_draft(draft.x_norm.as_buf(), el.q.pay.as_buf(), el.q.sc.as_buf(), draft.q.as_buf(), 1, q_dim, h, false);
                tape.n2_nf4_gemv_draft(draft.x_norm.as_buf(), el.k.pay.as_buf(), el.k.sc.as_buf(), draft.k.as_buf(), 1, kv_dim, h, false);
                tape.n2_nf4_gemv_draft(draft.x_norm.as_buf(), el.v.pay.as_buf(), el.v.sc.as_buf(), draft.v.as_buf(), 1, kv_dim, h, false);
                tape.qk_norm_rope(draft.q.as_buf(), Some(el.q_norm.as_buf()), 1, draft.nq, draft.hd, pos, eps, draft.rope_theta);
                tape.qk_norm_rope(draft.k.as_buf(), Some(el.k_norm.as_buf()), 1, draft.nk, draft.hd, pos, eps, draft.rope_theta);
                let ap = OpsAttnParams {
                    count: 1,
                    base_pos: pos as u32,
                    nq: draft.nq as u32,
                    nk: draft.nk as u32,
                    head_dim: draft.hd as u32,
                    kv_cap: el.kv_cap as u32,
                    sliding: el.window as u32,
                    d_rel: 0,
                    rel_extent: 0,
                    has_sink: 0,
                    has_gate: 0,
                    kv_int8: 0,
                    scale,
                    splits: SPLIT_K_PARTS,
                    k_clip_thresh: 0.0,
                    v_norm_eps: 0.0,
                };
                tape.kv_write(draft.k.as_buf(), draft.v.as_buf(), el.k_cache.as_buf(), el.v_cache.as_buf(), None, None, ap);
                tape.attn_flash_tree_with_xh(
                    draft.q.as_buf(), el.k_cache.as_buf(), el.v_cache.as_buf(),
                    None, None, None, None, None, None,
                    draft.attn_out.as_buf(), None,
                    Some(self.scratch.part_ml.as_buf()), Some(self.scratch.part_o.as_buf()), None, ap,
                );
                tape.n2_nf4_gemv_draft(draft.attn_out.as_buf(), el.o.pay.as_buf(), el.o.sc.as_buf(), draft.o_out.as_buf(), 1, h, q_dim, false);
                tape.add_resid(draft.h_cur.as_buf(), draft.o_out.as_buf(), h);
                tape.rms_norm(draft.h_cur.as_buf(), None, Some(el.post_norm.as_buf()), draft.x_norm.as_buf(), 1, h, eps, 0.0);
                tape.n2_nf4_gemv_draft(draft.x_norm.as_buf(), el.gate.pay.as_buf(), el.gate.sc.as_buf(), draft.gate.as_buf(), 1, inter, h, false);
                tape.n2_nf4_gemv_draft(draft.x_norm.as_buf(), el.up.pay.as_buf(), el.up.sc.as_buf(), draft.up.as_buf(), 1, inter, h, false);
                tape.swiglu_mul(draft.gate.as_buf(), draft.up.as_buf(), draft.mlp_mid.as_buf(), inter);
                tape.n2_nf4_gemv_draft(draft.mlp_mid.as_buf(), el.down.pay.as_buf(), el.down.sc.as_buf(), draft.mlp_out.as_buf(), 1, h, inter, false);
                tape.add_resid(draft.h_cur.as_buf(), draft.mlp_out.as_buf(), h);
            }
            tape.rms_norm(draft.h_cur.as_buf(), None, Some(draft.rec_norm_scaled.as_buf()), draft.rec_cur.as_buf(), 1, h, eps, 0.0);
            tape.rms_norm(draft.h_cur.as_buf(), None, Some(draft.norm_weight.as_buf()), draft.x_norm.as_buf(), 1, h, eps, 0.0);
            tape.n2_rot_q(draft.x_norm.as_buf(), self.head_sg.as_buf(), self.head_q.as_buf(), draft.x_rot.as_buf(), 1, 9, h / 9);
            tape.n2_nf_gemv(4, draft.x_rot.as_buf(), self.head_t1_pay.as_buf(), self.head_t1_sc.as_buf(), draft.logits.as_buf(), 1, self.head_n4, h, false);
            tape.n2_dense_f16_gemv(draft.x_norm.as_buf(), self.head_t0_w.as_buf(), draft.logits.at(self.head_n4 * 4), 1, self.head_n0, h, false);
            tape.n2_draft_argmax(
                draft.logits.as_buf(),
                draft.vocab_ids_gpu.as_buf(),
                draft.proposed_toks.as_buf(),
                compute_prob.then(|| draft.proposed_probs.as_buf()),
                n_draft_vocab,
                step,
            );
        }
        // Single Metal submission & sync for ALL draft steps (+ deferred rollback/tap inject) (#1 + #6)!
        tape.execute(gpu, &[])?;

        let toks = draft.proposed_toks.as_slice::<u32>(max_drafts);
        let probs = compute_prob.then(|| draft.proposed_probs.as_slice::<f32>(max_drafts));
        let mut out = Vec::with_capacity(max_drafts);
        for step in 0..max_drafts {
            let next_tok = toks[step];
            out.push(next_tok);
            if c.is_eos(next_tok) {
                break;
            }
            if let Some(ps) = probs {
                if step + 1 < max_drafts && ps[step] < self.draft_min_prob {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn verify_greedy(&mut self, c: &Checkpoint, tokens: &[u32], base_pos: usize) -> Result<(Vec<u32>, usize), String> {
        let count = tokens.len();
        if !(1..=VERIFY_MAX_TOK).contains(&count) {
            return Err(format!("neutrino2: invalid verify window {count}"));
        }
        let gpu = c.gpu()?;
        let target_ids = self.forward_chunk_impl(gpu, tokens, base_pos, true, false, count > 1)?.2;
        let accepted = target_ids.iter().zip(&tokens[1..]).take_while(|(a, b)| a == b).count();
        let keep = accepted + 1;
        let mut emitted = target_ids;
        emitted.truncate(keep);
        // Defer conv_hist rollback + tap injection into next propose_mtp() / forward_chunk_impl() (#6)!
        self.pending_post = Some(PendingPostVerify { keep, count, base_pos });
        Ok((emitted, 0))
    }

    pub(crate) fn vocab_size(&self) -> usize { self.cfg.unpadded_vocab }
    pub(crate) fn context_limit(&self) -> usize { self.limit }
    pub(crate) fn set_context_limit(&mut self, max_len: usize) { self.limit = max_len.min(self.cfg.max_pos); }

    fn ensure_scratch(&mut self, gpu: &Linear, count: usize) -> Result<(), String> {
        if count > self.scratch.cap {
            self.scratch = N2Scratch::new(gpu, &self.cfg, count.next_power_of_two())?;
        }
        Ok(())
    }

    fn encode_head(&mut self, x_norm_buf: OpsBuf, logits_out: OpsBuf, win_ids: OpsBuf, win_vals: OpsBuf) {
        let h = self.cfg.hidden;
        self.tape.n2_rot_q(x_norm_buf, self.head_sg.as_buf(), self.head_q.as_buf(), self.scratch.x_rot.as_buf(), 1, 9, h / 9);
        self.tape.n2_nf_gemv(4, self.scratch.x_rot.as_buf(), self.head_t1_pay.as_buf(), self.head_t1_sc.as_buf(), self.scratch.logits_sorted.as_buf(), 1, self.head_n4, h, false);
        self.tape.n2_nf_gemv(3, self.scratch.x_rot.as_buf(), self.head_t2_pay.as_buf(), self.head_t2_sc.as_buf(), self.scratch.logits_sorted.at(self.head_n4 * 4), 1, self.head_n3, h, false);
        self.tape.n2_trellis_gemv(self.scratch.x_rot.as_buf(), self.head_t3_pay.as_buf(), self.head_t3_al.as_buf(), self.vocab_lut.as_buf(), self.scratch.logits_sorted.at((self.head_n4 + self.head_n3) * 4), 1, self.head_nt, h, 8, false);
        self.tape.n2_dense_f16_gemv(x_norm_buf, self.head_t0_w.as_buf(), self.scratch.logits_sorted.at((self.head_n4 + self.head_n3 + self.head_nt) * 4), 1, self.head_n0, h, false);
        self.tape.n2_head_scatter_greedy(self.scratch.logits_sorted.as_buf(), self.head_inv_perm.as_buf(), logits_out, win_ids, win_vals, self.cfg.unpadded_vocab, self.cfg.final_logit_softcap);
    }

    pub(crate) fn advance_tokens(&mut self, c: &Checkpoint, tokens: &[u32], pos: usize) -> Result<(), String> {
        let _ = self.forward_tokens(c, tokens, pos, false, false)?;
        Ok(())
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
        need_logits: bool,
        emit: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        if tokens.is_empty() { return Err("neutrino2: empty token slice".into()); }
        let gpu = c.gpu()?;
        let mut cur_pos = pos;
        let mut off = 0usize;
        let mut last_logits = Vec::new();
        let mut last_tok = None;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(PREFILL_CHUNK);
            let is_last = off + take == tokens.len();
            let (lg, tok) = self.forward_chunk(gpu, &tokens[off..off + take], cur_pos, is_last && emit, is_last && need_logits)?;
            if is_last && emit {
                last_logits = lg;
                last_tok = tok;
            }
            cur_pos += take;
            off += take;
        }
        Ok((last_logits, last_tok))
    }

    fn forward_chunk(
        &mut self,
        gpu: &Linear,
        tokens: &[u32],
        base_pos: usize,
        emit: bool,
        need_logits: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let (lg, tok, _) = self.forward_chunk_impl(gpu, tokens, base_pos, emit, need_logits, false)?;
        if let Some(draft) = self.draft.as_mut() {
            if base_pos < DRAFT_MAX_CTX {
                draft.inject_taps(gpu, base_pos, tokens.len())?;
            }
        }
        Ok((lg, tok))
    }

    #[expect(clippy::type_complexity)]
    fn forward_chunk_impl(
        &mut self,
        gpu: &Linear,
        tokens: &[u32],
        base_pos: usize,
        emit: bool,
        need_logits: bool,
        emit_all_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>, Vec<u32>), String> {
        let count = tokens.len();
        self.flush_pending_post(gpu)?;
        let h = self.cfg.hidden;
        let q_dim = self.cfg.nq * self.cfg.hd;
        let kv_dim = self.cfg.nk * self.cfg.hd;
        let eps = self.cfg.eps;
        let inv_s5 = 5.0f32.sqrt().recip();
        let inv_s9 = 1.0f32 / 3.0f32;
        let block_bytes = count * h * 4;

        self.ensure_scratch(gpu, count)?;
        let capture_taps = self.draft.is_some() && base_pos < DRAFT_MAX_CTX;
        if capture_taps {
            self.draft.as_mut().unwrap().ensure_tap_cap(gpu, count)?;
        }
        let save_conv_hist = self.draft.is_some() && count <= VERIFY_MAX_TOK && emit_all_greedy;
        let tap_visits = self.draft.as_ref().map(|d| d.tap_visits).unwrap_or([17, 29, 41]);
        if count <= 16 {
            let k_hi = base_pos + count;
            let mut need_splits = if k_hi <= 256 { k_hi.div_ceil(64) }
                else if k_hi <= 8192 { 4 + (k_hi - 256).div_ceil(256) }
                else if k_hi <= 32768 { 35 + (k_hi - 8192).div_ceil(512) }
                else { 83 + (k_hi - 32768).div_ceil(1024) };
            need_splits = need_splits.max(self.cfg.sliding_window.div_ceil(128) + 2);
            self.scratch.ensure_part_splits(gpu, &self.cfg, need_splits.max(1))?;
        }
        for vc in &mut self.visits {
            vc.ensure_cap(gpu, base_pos + count, base_pos)?;
        }

        // Embed tokens
        self.emb_scratch.clear();
        self.emb_scratch.reserve(count * h);
        for &tok in tokens {
            self.embed.lookup_into(&self._file, tok, &mut self.emb_scratch)?;
        }
        self.scratch.x_cur.as_mut_slice::<f32>(count * h).copy_from_slice(&self.emb_scratch);

        self.tape.clear();
        self.tape.rms_norm(self.scratch.x_cur.as_buf(), None, Some(self.embed_norm.as_buf()), self.scratch.x_cur.as_buf(), count, h, eps, 0.0);

        let mut n_blocks = 0usize;
        let mut prelude_blocks = 0usize;
        let mut bank_len = 0usize;
        let n_visits = self.cfg.layer_indices.len();
        let core_len = self.cfg.core_end - self.cfg.core_start;
        let p2_end = self.cfg.core_start + 2 * core_len - 1;
        let p3_start = p2_end + 1;
        let p3_end = self.cfg.core_start + self.cfg.num_passes * core_len - 1;
        let loop_active = count == 1 && emit && self.infer_loop.mode != LoopMode::Off && self.loop_bufs.is_some();
        let mut rk2_stage = 0u8;
        let mut rk2_reenter_bank = false;
        let mut n_blocks_snap = 0usize;
        let mut loopcd_ready = false;

        let mut visit = 0usize;
        while visit < n_visits {
            let li = self.cfg.layer_indices[visit];
            if li == self.cfg.core_start {
                if visit == li {
                    self.tape.copy_buf(self.scratch.x_cur.as_buf(), self.scratch.prelude_x.as_buf(), block_bytes);
                    prelude_blocks = n_blocks;
                } else if rk2_reenter_bank {
                    rk2_reenter_bank = false;
                    self.tape.copy_buf(self.scratch.prelude_x.as_buf(), self.scratch.x_cur.as_buf(), block_bytes);
                    n_blocks = prelude_blocks;
                } else {
                    let mut bi = 0usize;
                    for sb in (prelude_blocks + 1)..n_blocks {
                        self.tape.rms_norm(self.scratch.blocks.at(sb * block_bytes), None, None, self.scratch.bank.at(bi * block_bytes), count, h, 1e-6, 0.0);
                        bi += 1;
                    }
                    self.tape.rms_norm(self.scratch.x_cur.as_buf(), None, None, self.scratch.bank.at(bi * block_bytes), count, h, 1e-6, 0.0);
                    bi += 1;
                    bank_len = bi;
                    self.tape.copy_buf(self.scratch.prelude_x.as_buf(), self.scratch.x_cur.as_buf(), block_bytes);
                    n_blocks = prelude_blocks;
                }
            }

            let has_messages = bank_len > 0 && li >= self.cfg.core_start && li < self.cfg.core_end;
            if has_messages {
                self.tape.attn_residual(
                    self.scratch.bank.as_buf(), None, self.message_queries[li - self.cfg.core_start].as_buf(),
                    self.scratch.messages.as_buf(), count, h, bank_len, 4, false, true, 1e-6,
                );
            }

            let layer = &self.layers[li];
            let vc = &self.visits[visit];

            let n_mixed = if let Some(q_res) = &layer.attn_res_q {
                let nq_res = if layer.is_sliding { 1 } else { 3 };
                self.tape.attn_residual(
                    self.scratch.blocks.as_buf(), Some(self.scratch.x_cur.as_buf()), q_res.as_buf(),
                    self.scratch.mixed.as_buf(), count, h, n_blocks, nq_res, self.cfg.attn_res_norm_values, false, 1e-6,
                );
                nq_res
            } else { 0 };
            let src_for_part = |part: usize| -> OpsBuf {
                if n_mixed == 0 { self.scratch.x_cur.as_buf() }
                else { self.scratch.mixed.at(part.min(n_mixed - 1) * block_bytes) }
            };

            let (q_in_buf, k_in_buf, v_in_buf, q_pre_rot) = if layer.is_sliding && !has_messages {
                self.tape.n2_rms_rot_q(
                    src_for_part(0), layer.input_norm.as_ref().unwrap().as_buf(),
                    layer.sg_attn.as_buf(), layer.q_attn.as_buf(),
                    self.scratch.x_rot.as_buf(), Some(self.scratch.q_in.as_buf()),
                    count, 9, h / 9, eps,
                );
                (self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf(), true)
            } else {
                let dsts = [self.scratch.q_in.as_buf(), self.scratch.k_in.as_buf(), self.scratch.v_in.as_buf()];
                let norms = if layer.is_sliding {
                    let w = layer.input_norm.as_ref().unwrap().as_buf();
                    [w, w, w]
                } else {
                    [layer.q_norm.as_ref().unwrap().as_buf(), layer.k_norm.as_ref().unwrap().as_buf(), layer.v_norm.as_ref().unwrap().as_buf()]
                };
                if has_messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    let d_items = [
                        (src_for_part(0), self.scratch.messages.at(0), ctrls[0].down.as_buf(), self.scratch.msg_hid[0].as_buf()),
                        (src_for_part(1), self.scratch.messages.at(block_bytes), ctrls[1].down.as_buf(), self.scratch.msg_hid[1].as_buf()),
                        (src_for_part(2), self.scratch.messages.at(2 * block_bytes), ctrls[2].down.as_buf(), self.scratch.msg_hid[2].as_buf()),
                    ];
                    let g_items = [
                        (src_for_part(0), self.scratch.messages.at(0), self.scratch.msg_hid[0].as_buf(), ctrls[0].forget.as_buf(), ctrls[0].gain.as_buf(), self.scratch.x_norm[0].as_buf()),
                        (src_for_part(1), self.scratch.messages.at(block_bytes), self.scratch.msg_hid[1].as_buf(), ctrls[1].forget.as_buf(), ctrls[1].gain.as_buf(), self.scratch.x_norm[1].as_buf()),
                        (src_for_part(2), self.scratch.messages.at(2 * block_bytes), self.scratch.msg_hid[2].as_buf(), ctrls[2].forget.as_buf(), ctrls[2].gain.as_buf(), self.scratch.x_norm[2].as_buf()),
                    ];
                    self.tape.n2_msg_ctrl_down_batch_f16(&d_items, count, h, self.cfg.gate_rank, eps);
                    self.tape.n2_msg_gate_batch_f16(&g_items, count, h, self.cfg.gate_rank);
                    self.tape.n2_rms_rot_q(
                        self.scratch.x_norm[0].as_buf(), norms[0],
                        layer.sg_attn.as_buf(), layer.q_attn.as_buf(),
                        self.scratch.x_rot.as_buf(), Some(dsts[0]),
                        count, 9, h / 9, eps,
                    );
                } else {
                    self.tape.n2_rms_rot_q(
                        src_for_part(0), norms[0],
                        layer.sg_attn.as_buf(), layer.q_attn.as_buf(),
                        self.scratch.x_rot.as_buf(), Some(dsts[0]),
                        count, 9, h / 9, eps,
                    );
                }
                (dsts[0], dsts[1], dsts[2], true)
            };

            // x_rot already holds rotated q_in via fused n2_rms_rot_q!
            let same_qkv = layer.is_sliding && !has_messages;
            let _ = q_pre_rot;
            self.tape.n2_nf_gemv(layer.q_proj.bits, self.scratch.x_rot.as_buf(), layer.q_proj.pay.as_buf(), layer.q_proj.sc.as_buf(), self.scratch.attn_q.as_buf(), count, q_dim, h, false);
            if let (Some(ea), Some(eb)) = (&layer.q_proj.eora_a, &layer.q_proj.eora_b) {
                self.tape.lora_add(q_in_buf, eb.as_buf(), ea.as_buf(), self.scratch.attn_q.as_buf(), count, h, q_dim, layer.q_proj.eora_rank, 1.0);
            }
            self.tape.n2_nf_gemv(layer.r_proj.bits, self.scratch.x_rot.as_buf(), layer.r_proj.pay.as_buf(), layer.r_proj.sc.as_buf(), self.scratch.attn_r.as_buf(), count, self.cfg.nq * self.cfg.d_rel, h, false);
            self.tape.n2_nf_gemv(layer.gate_proj.bits, self.scratch.x_rot.as_buf(), layer.gate_proj.pay.as_buf(), layer.gate_proj.sc.as_buf(), self.scratch.attn_gate.as_buf(), count, q_dim, h, false);
            self.tape.n2_dense_f16_gemv(q_in_buf, layer.sink_proj.as_buf(), self.scratch.attn_sink.as_buf(), count, self.cfg.nq, h, false);
            if same_qkv {
                self.tape.n2_nf_gemv(layer.k_proj.bits, self.scratch.x_rot.as_buf(), layer.k_proj.pay.as_buf(), layer.k_proj.sc.as_buf(), self.scratch.attn_k.as_buf(), count, kv_dim, h, false);
                self.tape.n2_nf_gemv(layer.v_proj.bits, self.scratch.x_rot.as_buf(), layer.v_proj.pay.as_buf(), layer.v_proj.sc.as_buf(), self.scratch.attn_v.as_buf(), count, kv_dim, h, false);
            } else {
                let is_dyn = matches!(layer.kv_conv, N2KvConv::Dynamic { .. });
                let (k_src, k_gamma, v_src, v_gamma) = if layer.is_sliding {
                    let w = layer.input_norm.as_ref().unwrap().as_buf();
                    if has_messages { (self.scratch.x_norm[1].as_buf(), w, self.scratch.x_norm[2].as_buf(), w) }
                    else { (src_for_part(1), w, src_for_part(2), w) }
                } else {
                    let kw = layer.k_norm.as_ref().unwrap().as_buf();
                    let vw = layer.v_norm.as_ref().unwrap().as_buf();
                    if has_messages { (self.scratch.x_norm[1].as_buf(), kw, self.scratch.x_norm[2].as_buf(), vw) }
                    else { (src_for_part(1), kw, src_for_part(2), vw) }
                };
                self.tape.n2_rms_rot_q(
                    k_src, k_gamma, layer.sg_attn.as_buf(), layer.q_attn.as_buf(),
                    self.scratch.x_rot.as_buf(), is_dyn.then_some(k_in_buf),
                    count, 9, h / 9, eps,
                );
                self.tape.n2_nf_gemv(layer.k_proj.bits, self.scratch.x_rot.as_buf(), layer.k_proj.pay.as_buf(), layer.k_proj.sc.as_buf(), self.scratch.attn_k.as_buf(), count, kv_dim, h, false);
                if let N2KvConv::Dynamic { k_proj, .. } = &layer.kv_conv {
                    self.tape.n2_dense_f16_gemv(k_in_buf, k_proj.as_buf(), self.scratch.dyn_kw.as_buf(), count, self.cfg.nk * 4, h, false);
                }
                self.tape.n2_rms_rot_q(
                    v_src, v_gamma, layer.sg_attn.as_buf(), layer.q_attn.as_buf(),
                    self.scratch.x_rot.as_buf(), is_dyn.then_some(v_in_buf),
                    count, 9, h / 9, eps,
                );
                self.tape.n2_nf_gemv(layer.v_proj.bits, self.scratch.x_rot.as_buf(), layer.v_proj.pay.as_buf(), layer.v_proj.sc.as_buf(), self.scratch.attn_v.as_buf(), count, kv_dim, h, false);
                if let N2KvConv::Dynamic { v_proj, .. } = &layer.kv_conv {
                    self.tape.n2_dense_f16_gemv(v_in_buf, v_proj.as_buf(), self.scratch.dyn_vw.as_buf(), count, self.cfg.nk * 4, h, false);
                }
            }

            // Attention KV conv + clip + write + flash
            let (lf, la) = if !layer.is_sliding && self.cfg.log_scaling_floor > 0.0 {
                (self.cfg.log_scaling_floor, self.cfg.log_scaling_alpha)
            } else { (0.0, 0.0) };
            let attn_p = OpsAttnParams {
                count: count as u32,
                base_pos: base_pos as u32,
                nq: self.cfg.nq as u32,
                nk: self.cfg.nk as u32,
                head_dim: self.cfg.hd as u32,
                kv_cap: vc.kv_cap as u32,
                sliding: layer.sliding as u32,
                d_rel: self.cfg.d_rel as u32,
                rel_extent: layer.rel_extent as u32,
                has_sink: 1 | if self.cfg.d_rel > 0 { 4 } else { 0 },
                has_gate: 1,
                kv_int8: self.kv_mode,
                scale: (self.cfg.hd as f32).sqrt().recip(),
                splits: SPLIT_K_PARTS,
                k_clip_thresh: self.cfg.qk_l2_clip,
                v_norm_eps: if self.cfg.use_value_norm { eps } else { 0.0 },
            };
            if count <= 16 {
                let (kh0, kh1) = if save_conv_hist {
                    let hs = vc.conv_hists.as_ref().unwrap();
                    (Some(hs[0].as_buf()), Some(hs[1].as_buf()))
                } else {
                    (None, None)
                };
                self.tape.qr_clip_scale_tree(
                    self.scratch.attn_q.as_buf(), layer.q_scale.as_buf(),
                    self.scratch.attn_r.as_buf(), layer.rel_scale.as_buf(),
                    None, count, self.cfg.nq, self.cfg.hd, self.cfg.d_rel, base_pos,
                    self.cfg.qk_l2_clip, self.cfg.rel_l2_clip, lf, la,
                );
                match &layer.kv_conv {
                    N2KvConv::Static { k_w, v_w } => self.tape.kv_conv_write_tree(
                        self.scratch.attn_k.as_buf(), self.scratch.attn_v.as_buf(),
                        vc.k_cache.as_buf(), vc.v_cache.as_buf(),
                        vc.k_scales.as_ref().map(OpsBuffer::as_buf), vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                        k_w.as_buf(), v_w.as_buf(), vc.convs[0].as_buf(), vc.convs[1].as_buf(),
                        None, None, kh0, kh1, None, attn_p,
                    ),
                    N2KvConv::Dynamic { k_static, v_static, .. } => self.tape.kv_conv_write_tree(
                        self.scratch.attn_k.as_buf(), self.scratch.attn_v.as_buf(),
                        vc.k_cache.as_buf(), vc.v_cache.as_buf(),
                        vc.k_scales.as_ref().map(OpsBuffer::as_buf), vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                        k_static.as_buf(), v_static.as_buf(), vc.convs[0].as_buf(), vc.convs[1].as_buf(),
                        Some(self.scratch.dyn_kw.as_buf()), Some(self.scratch.dyn_vw.as_buf()),
                        kh0, kh1, None, attn_p,
                    ),
                }
            } else {
                match &layer.kv_conv {
                    N2KvConv::Static { k_w, v_w } => {
                        self.tape.short_conv_tree(self.scratch.attn_k.as_buf(), k_w.as_buf(), vc.convs[0].as_buf(), None, self.scratch.attn_k_conv.as_buf(), None, None, count, kv_dim, inv_s5);
                        self.tape.short_conv_tree(self.scratch.attn_v.as_buf(), v_w.as_buf(), vc.convs[1].as_buf(), None, self.scratch.attn_v_conv.as_buf(), None, None, count, kv_dim, inv_s5);
                    }
                    N2KvConv::Dynamic { k_static, v_static, .. } => {
                        self.tape.dyn_short_conv_tree(self.scratch.attn_k.as_buf(), k_static.as_buf(), self.scratch.dyn_kw.as_buf(), vc.convs[0].as_buf(), self.scratch.attn_k_conv.as_buf(), None, None, count, kv_dim, self.cfg.nk, inv_s9);
                        self.tape.dyn_short_conv_tree(self.scratch.attn_v.as_buf(), v_static.as_buf(), self.scratch.dyn_vw.as_buf(), vc.convs[1].as_buf(), self.scratch.attn_v_conv.as_buf(), None, None, count, kv_dim, self.cfg.nk, inv_s9);
                    }
                }
                self.tape.qr_clip_scale_tree(
                    self.scratch.attn_q.as_buf(), layer.q_scale.as_buf(),
                    self.scratch.attn_r.as_buf(), layer.rel_scale.as_buf(),
                    None, count, self.cfg.nq, self.cfg.hd, self.cfg.d_rel, base_pos,
                    self.cfg.qk_l2_clip, self.cfg.rel_l2_clip, lf, la,
                );
                self.tape.l2_clip_scale(self.scratch.attn_k_conv.as_buf(), None, count, self.cfg.nk, self.cfg.hd, base_pos, self.cfg.qk_l2_clip, 1e-6, 0.0, 0.0);
                if self.cfg.use_value_norm {
                    self.tape.rms_norm(self.scratch.attn_v_conv.as_buf(), None, None, self.scratch.attn_v_conv.as_buf(), count * self.cfg.nk, self.cfg.hd, eps, 0.0);
                }
                self.tape.kv_write(self.scratch.attn_k_conv.as_buf(), self.scratch.attn_v_conv.as_buf(), vc.k_cache.as_buf(), vc.v_cache.as_buf(), vc.k_scales.as_ref().map(OpsBuffer::as_buf), vc.v_scales.as_ref().map(OpsBuffer::as_buf), attn_p);
            }
            self.tape.attn_flash_tree_with_xh(
                self.scratch.attn_q.as_buf(), vc.k_cache.as_buf(), vc.v_cache.as_buf(),
                vc.k_scales.as_ref().map(OpsBuffer::as_buf), vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                Some(self.scratch.attn_r.as_buf()), Some(layer.rel_proj.as_buf()),
                Some(self.scratch.attn_sink.as_buf()), Some(self.scratch.attn_gate.as_buf()),
                self.scratch.attn_out.as_buf(), None,
                Some(self.scratch.part_ml.as_buf()), Some(self.scratch.part_o.as_buf()), None, attn_p,
            );

            // O projection (rotated qdim=3, hdim=1024) + optional EoRA + optional WSP
            self.tape.n2_rot_q(self.scratch.attn_out.as_buf(), layer.sg_o.as_buf(), layer.q_o.as_buf(), self.scratch.attn_out_rot.as_buf(), count, 3, q_dim / 3);
            self.tape.n2_nf_gemv(layer.o_proj.bits, self.scratch.attn_out_rot.as_buf(), layer.o_proj.pay.as_buf(), layer.o_proj.sc.as_buf(), self.scratch.attn_proj_out.as_buf(), count, h, q_dim, false);
            if let (Some(ea), Some(eb)) = (&layer.o_proj.eora_a, &layer.o_proj.eora_b) {
                self.tape.lora_add(self.scratch.attn_out.as_buf(), eb.as_buf(), ea.as_buf(), self.scratch.attn_proj_out.as_buf(), count, q_dim, h, layer.o_proj.eora_rank, 1.0);
            }
            if let Some((a, b, rank, scale)) = &layer.wsp_o {
                self.tape.lora_add(self.scratch.attn_out.as_buf(), a.as_buf(), b.as_buf(), self.scratch.attn_proj_out.as_buf(), count, q_dim, h, *rank, *scale);
            }
            self.tape.short_conv_tree(
                self.scratch.attn_proj_out.as_buf(), layer.attn_sconv_w.as_buf(), vc.convs[2].as_buf(),
                if layer.is_block_boundary { None } else { Some(self.scratch.x_cur.as_buf()) },
                self.scratch.resid.as_buf(),
                save_conv_hist.then(|| vc.conv_hists.as_ref().unwrap()[2].as_buf()),
                None, count, h, inv_s5,
            );
            if layer.is_block_boundary {
                self.tape.copy_buf(self.scratch.x_cur.as_buf(), self.scratch.blocks.at(n_blocks * block_bytes), block_bytes);
                n_blocks += 1;
            }

            // MLP input AttentionResidual + optional msg controller + post_attn_norm + router
            self.tape.attn_residual(
                self.scratch.blocks.as_buf(), Some(self.scratch.resid.as_buf()), layer.mlp_res_q.as_buf(),
                self.scratch.mlp_in.as_buf(), count, h, n_blocks, 1, self.cfg.attn_res_norm_values, false, 1e-6,
            );
            let mlp_pre_norm = if has_messages {
                let ctrls = layer.controllers.as_ref().unwrap();
                let d_items = [(self.scratch.mlp_in.as_buf(), self.scratch.messages.at(3 * block_bytes), ctrls[3].down.as_buf(), self.scratch.msg_hid[0].as_buf())];
                let g_items = [(self.scratch.mlp_in.as_buf(), self.scratch.messages.at(3 * block_bytes), self.scratch.msg_hid[0].as_buf(), ctrls[3].forget.as_buf(), ctrls[3].gain.as_buf(), self.scratch.x_norm[0].as_buf())];
                self.tape.n2_msg_ctrl_down_batch_f16(&d_items, count, h, self.cfg.gate_rank, eps);
                self.tape.n2_msg_gate_batch_f16(&g_items, count, h, self.cfg.gate_rank);
                self.scratch.x_norm[0].as_buf()
            } else {
                self.scratch.mlp_in.as_buf()
            };
            self.tape.n2_rms_rot_q(
                mlp_pre_norm, layer.post_attn_norm.as_buf(),
                layer.sg_gu.as_buf(), layer.q_gu.as_buf(),
                self.scratch.mlp_rot.as_buf(), Some(self.scratch.mlp_in.as_buf()),
                count, 9, h / 9, eps,
            );
            self.tape.n2_dense_f16_gemv(self.scratch.mlp_in.as_buf(), layer.router_proj.as_buf(), self.scratch.route_logits.as_buf(), count, self.cfg.n_experts, h, false);
            self.tape.moe_route(
                self.scratch.route_logits.as_buf(), Some(layer.router_bias.as_buf()),
                self.scratch.top_ids.as_buf(), self.scratch.top_wts.as_buf(),
                OpsRouteParams {
                    count: count as u32, n_experts: self.cfg.n_experts as u32, top_k: self.cfg.top_k as u32,
                    use_sigmoid: 1, has_bias: 1, route_scale: self.cfg.route_scale, top_p: self.moe_top_p,
                },
            );

            // Trellis MoE (gu + softcapped SwiGLU -> rotate -> dn weighted combine [+ fused sconv for count <= 16])
            self.tape.n2_moe_trellis_gu_act(
                self.scratch.mlp_rot.as_buf(), self.scratch.top_ids.as_buf(),
                layer.gu_pay.as_buf(), layer.gu_al.as_buf(), layer.moe_meta.as_buf(), self.exp_lut.as_buf(),
                self.scratch.moe_mid.as_buf(), count, self.cfg.top_k, self.cfg.inter, h,
                self.cfg.gate_softcap, self.cfg.up_softcap,
            );
            self.tape.n2_rot_q(self.scratch.moe_mid.as_buf(), layer.sg_dn.as_buf(), layer.q_dn.as_buf(), self.scratch.moe_mid_rot.as_buf(), count * self.cfg.top_k, 9, self.cfg.inter / 9);
            if count <= 16 {
                self.tape.n2_moe_trellis_dn_acc_sconv(
                    self.scratch.moe_mid_rot.as_buf(), self.scratch.top_ids.as_buf(), self.scratch.top_wts.as_buf(),
                    layer.dn_pay.as_buf(), layer.dn_al.as_buf(), layer.moe_meta.as_buf(), self.exp_lut.as_buf(),
                    layer.mlp_sconv_w.as_buf(), vc.convs[3].as_buf(),
                    Some(self.scratch.resid.as_buf()),
                    save_conv_hist.then(|| vc.conv_hists.as_ref().unwrap()[3].as_buf()),
                    self.scratch.x_cur.as_buf(),
                    count, self.cfg.top_k, h, self.cfg.inter, inv_s5,
                );
            } else {
                self.tape.n2_moe_trellis_dn_acc(
                    self.scratch.moe_mid_rot.as_buf(), self.scratch.top_ids.as_buf(), self.scratch.top_wts.as_buf(),
                    layer.dn_pay.as_buf(), layer.dn_al.as_buf(), layer.moe_meta.as_buf(), self.exp_lut.as_buf(),
                    self.scratch.mlp_out.as_buf(), count, self.cfg.top_k, h, self.cfg.inter,
                );
                self.tape.short_conv_tree(
                    self.scratch.mlp_out.as_buf(), layer.mlp_sconv_w.as_buf(), vc.convs[3].as_buf(),
                    Some(self.scratch.resid.as_buf()), self.scratch.x_cur.as_buf(),
                    save_conv_hist.then(|| vc.conv_hists.as_ref().unwrap()[3].as_buf()),
                    None, count, h, inv_s5,
                );
            }
            if capture_taps {
                let d = self.draft.as_ref().unwrap();
                for ti in 0..3 {
                    if visit == tap_visits[ti] {
                        self.tape.copy_buf(self.scratch.x_cur.as_buf(), d.taps[ti].as_buf(), block_bytes);
                    }
                }
            }

            // Training-free looping hooks (LoopCd / Euler / Rk2)
            if loop_active {
                match self.infer_loop.mode {
                    LoopMode::LoopCd if visit == p2_end => {
                        let lb = self.loop_bufs.as_ref().unwrap();
                        self.tape.attn_residual(self.scratch.blocks.as_buf(), Some(self.scratch.x_cur.as_buf()), self.final_res_q.as_buf(), self.scratch.mlp_in.as_buf(), 1, h, n_blocks, 1, self.cfg.attn_res_norm_values, false, 1e-6);
                        self.tape.rms_norm(self.scratch.mlp_in.as_buf(), None, Some(self.final_norm.as_buf()), self.scratch.x_norm[0].as_buf(), 1, h, eps, 0.0);
                        self.encode_head(self.scratch.x_norm[0].as_buf(), lb.logits_mid.as_buf(), self.scratch.win_ids.as_buf(), self.scratch.win_vals.as_buf());
                        loopcd_ready = true;
                    }
                    LoopMode::Euler => {
                        if visit == p2_end {
                            self.tape.copy_buf(self.scratch.x_cur.as_buf(), self.loop_bufs.as_ref().unwrap().x_pass2.as_buf(), block_bytes);
                        } else if visit == p3_end {
                            self.tape.execute(gpu, &[])?;
                            self.tape.clear();
                            let a = self.infer_loop.alpha;
                            let x0 = self.loop_bufs.as_ref().unwrap().x_pass2.as_slice::<f32>(h);
                            let y1 = self.scratch.x_cur.as_mut_slice::<f32>(h);
                            for j in 0..h { y1[j] = x0[j] + a * (y1[j] - x0[j]); }
                        }
                    }
                    LoopMode::Rk2 => {
                        if visit == p2_end {
                            let lb = self.loop_bufs.as_ref().unwrap();
                            self.tape.copy_buf(self.scratch.x_cur.as_buf(), lb.x_pass2.as_buf(), block_bytes);
                            n_blocks_snap = n_blocks;
                            if n_blocks > 0 {
                                self.tape.copy_buf(self.scratch.blocks.as_buf(), lb.blocks_snap.as_buf(), n_blocks * block_bytes);
                            }
                            for sv in p3_start..=p3_end {
                                let svc = &self.visits[sv];
                                let kv_b = 3 * svc.nk * svc.hd * 4;
                                let h_b = 3 * h * 4;
                                for k in 0..2 { self.tape.copy_buf(svc.convs[k].as_buf(), lb.convs_snap[sv][k].as_buf(), kv_b); }
                                for k in 2..4 { self.tape.copy_buf(svc.convs[k].as_buf(), lb.convs_snap[sv][k].as_buf(), h_b); }
                            }
                        } else if visit == p3_end {
                            let a = self.infer_loop.alpha;
                            self.tape.execute(gpu, &[])?;
                            self.tape.clear();
                            if rk2_stage == 0 {
                                let lb = self.loop_bufs.as_mut().unwrap();
                                let x0 = lb.x_pass2.as_slice::<f32>(h);
                                let y1 = self.scratch.x_cur.as_slice::<f32>(h);
                                let ent_thresh = self.infer_loop.entropy_thresh;
                                let mut skip_stage1 = false;
                                if ent_thresh > 0.0 {
                                    let mut norm_x0_sq = 0.0f64;
                                    let mut norm_f1_sq = 0.0f64;
                                    for j in 0..h {
                                        let xv = x0[j] as f64;
                                        let f1 = (y1[j] - x0[j]) as f64;
                                        norm_x0_sq += xv * xv;
                                        norm_f1_sq += f1 * f1;
                                    }
                                    let rel_dv = (norm_f1_sq.sqrt() / (norm_x0_sq.sqrt() + 1e-6)) as f32;
                                    if rel_dv < ent_thresh {
                                        skip_stage1 = true;
                                    }
                                }
                                if skip_stage1 {
                                    let x0_ro = lb.x_pass2.as_slice::<f32>(h);
                                    let y1_mut = self.scratch.x_cur.as_mut_slice::<f32>(h);
                                    for j in 0..h {
                                        y1_mut[j] = x0_ro[j] + a * (y1_mut[j] - x0_ro[j]);
                                    }
                                } else {
                                    let xm = lb.x_mid.as_mut_slice::<f32>(h);
                                    for j in 0..h {
                                        let f1 = y1[j] - x0[j];
                                        lb.f1_cpu[j] = f1;
                                        let m = x0[j] + a * f1;
                                        lb.x_mid_cpu[j] = m;
                                        xm[j] = m;
                                    }
                                    if n_blocks_snap > 0 {
                                        self.tape.copy_buf(lb.blocks_snap.as_buf(), self.scratch.blocks.as_buf(), n_blocks_snap * block_bytes);
                                    }
                                    for sv in p3_start..=p3_end {
                                        let svc = &self.visits[sv];
                                        let kv_b = 3 * svc.nk * svc.hd * 4;
                                        let h_b = 3 * h * 4;
                                        for k in 0..2 { self.tape.copy_buf(lb.convs_snap[sv][k].as_buf(), svc.convs[k].as_buf(), kv_b); }
                                        for k in 2..4 { self.tape.copy_buf(lb.convs_snap[sv][k].as_buf(), svc.convs[k].as_buf(), h_b); }
                                    }
                                    if bank_len > 0 {
                                        self.tape.rms_norm(lb.x_mid.as_buf(), None, None, self.scratch.bank.at((bank_len - 1) * block_bytes), 1, h, 1e-6, 0.0);
                                    }
                                    n_blocks = n_blocks_snap;
                                    rk2_stage = 1;
                                    rk2_reenter_bank = true;
                                    visit = p3_start;
                                    continue;
                                }
                            } else {
                                let lb = self.loop_bufs.as_ref().unwrap();
                                let x0 = lb.x_pass2.as_slice::<f32>(h);
                                let y2 = self.scratch.x_cur.as_mut_slice::<f32>(h);
                                for j in 0..h {
                                    y2[j] = x0[j] + 0.5 * a * (lb.f1_cpu[j] + (y2[j] - lb.x_mid_cpu[j]));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            visit += 1;
        }

        let n_tiles = self.cfg.unpadded_vocab.div_ceil(512);
        if emit || capture_taps {
            self.tape.attn_residual(
                self.scratch.blocks.as_buf(), Some(self.scratch.x_cur.as_buf()), self.final_res_q.as_buf(),
                self.scratch.mlp_in.as_buf(), count, h, n_blocks, 1, self.cfg.attn_res_norm_values, false, 1e-6,
            );
            if capture_taps {
                let d = self.draft.as_ref().unwrap();
                self.tape.rms_norm(self.scratch.mlp_in.as_buf(), None, Some(self.final_norm.as_buf()), d.taps[3].as_buf(), count, h, eps, 0.0);
                if emit_all_greedy {
                    let xr = self.scratch.x_rot.as_buf();
                    self.tape.n2_rot_q(d.taps[3].as_buf(), self.head_sg.as_buf(), self.head_q.as_buf(), xr, count, 9, h / 9);
                    self.tape.n2_nf_gemv(4, xr, self.head_t1_pay.as_buf(), self.head_t1_sc.as_buf(), d.head_t1_out.as_buf(), count, self.head_n4, h, false);
                    self.tape.n2_nf_gemv(3, xr, self.head_t2_pay.as_buf(), self.head_t2_sc.as_buf(), d.head_t2_out.as_buf(), count, self.head_n3, h, false);
                    self.tape.n2_trellis_gemv(xr, self.head_t3_pay.as_buf(), self.head_t3_al.as_buf(), self.vocab_lut.as_buf(), d.head_t3_out.as_buf(), count, self.head_nt, h, 8, false);
                    self.tape.n2_dense_f16_gemv(d.taps[3].as_buf(), self.head_t0_w.as_buf(), d.head_t0_out.as_buf(), count, self.head_n0, h, false);
                    self.tape.n2_head_scatter_greedy_multi(
                        d.head_t1_out.as_buf(),
                        d.head_t2_out.as_buf(),
                        d.head_t3_out.as_buf(),
                        d.head_t0_out.as_buf(),
                        self.head_inv_perm.as_buf(),
                        d.verify_win_ids.as_buf(),
                        d.verify_win_vals.as_buf(),
                        count,
                        self.head_n4,
                        self.head_n3,
                        self.head_nt,
                        self.cfg.unpadded_vocab,
                        self.cfg.final_logit_softcap,
                    );
                } else if emit {
                    let last_off = (count - 1) * h * 4;
                    self.encode_head(d.taps[3].at(last_off), self.scratch.logits.as_buf(), self.scratch.win_ids.as_buf(), self.scratch.win_vals.as_buf());
                }
            } else if emit {
                let last_off = (count - 1) * h * 4;
                self.tape.rms_norm(self.scratch.mlp_in.at(last_off), None, Some(self.final_norm.as_buf()), self.scratch.x_norm[0].as_buf(), 1, h, eps, 0.0);
                self.encode_head(self.scratch.x_norm[0].as_buf(), self.scratch.logits.as_buf(), self.scratch.win_ids.as_buf(), self.scratch.win_vals.as_buf());
            }
        }

        self.tape.execute(gpu, &[])?;
        self.tape.clear();

        if !emit {
            return Ok((Vec::new(), None, Vec::new()));
        }
        if emit_all_greedy {
            let d = self.draft.as_ref().unwrap();
            let wids_all = d.verify_win_ids.as_slice::<u32>(count * n_tiles);
            let wvals_all = d.verify_win_vals.as_slice::<f32>(count * n_tiles);
            let mut ids = Vec::with_capacity(count);
            for tok_i in 0..count {
                let wids = &wids_all[tok_i * n_tiles..(tok_i + 1) * n_tiles];
                let wvals = &wvals_all[tok_i * n_tiles..(tok_i + 1) * n_tiles];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0u32;
                for (&id, &v) in wids.iter().zip(wvals.iter()) {
                    if v > best_v || (v == best_v && id < best_i) { best_v = v; best_i = id; }
                }
                ids.push(best_i);
            }
            let last = ids.last().copied();
            return Ok((Vec::new(), last, ids));
        }
        let winner = if loopcd_ready {
            let alpha = self.infer_loop.alpha;
            let mid = self.loop_bufs.as_ref().unwrap().logits_mid.as_slice::<f32>(self.cfg.unpadded_vocab);
            let fin = self.scratch.logits.as_mut_slice::<f32>(self.cfg.unpadded_vocab);
            let vlen = self.cfg.unpadded_vocab;
            let ent_thresh = self.infer_loop.entropy_thresh;
            let apply_cd = if ent_thresh > 0.0 && vlen > 1 {
                let mut max_m = f32::NEG_INFINITY;
                for &value in &mid[..vlen] {
                    if value > max_m { max_m = value; }
                }
                let mut z = 0.0f64;
                let mut z_num = 0.0f64;
                for &value in &mid[..vlen] {
                    let dz = (value - max_m) as f64;
                    let e = dz.exp();
                    z += e;
                    z_num += dz * e;
                }
                let h_norm = ((z.ln() - z_num / z.max(1e-30)) / (vlen as f64).ln()) as f32;
                h_norm >= ent_thresh
            } else {
                true
            };
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            if apply_cd {
                for i in 0..vlen {
                    let bl = (1.0 + alpha) * fin[i] - alpha * mid[i];
                    fin[i] = bl;
                    if bl > best_v { best_v = bl; best_i = i as u32; }
                }
            } else {
                for (i, &value) in fin[..vlen].iter().enumerate() {
                    if value > best_v { best_v = value; best_i = i as u32; }
                }
            }
            best_i
        } else {
            let wids = self.scratch.win_ids.as_slice::<u32>(n_tiles);
            let wvals = self.scratch.win_vals.as_slice::<f32>(n_tiles);
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for (&id, &v) in wids.iter().zip(wvals.iter()) {
                if v > best_v || (v == best_v && id < best_i) { best_v = v; best_i = id; }
            }
            best_i
        };
        let logits = if need_logits {
            self.scratch.logits.as_slice::<f32>(self.cfg.unpadded_vocab).to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, Some(winner), vec![winner]))
    }
}
