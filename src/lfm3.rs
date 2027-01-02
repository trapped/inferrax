//! LFM3 hybrid decoder. By default one Metal tape per chunk, with independent convolution
//! history and KV storage per sequence. Ordinary prefill returns only the last row.
mod eagle;
mod loopres;
use crate::{
    Checkpoint,
    linear::{Linear, NativeProjection},
    ops::{
        OpsAttnParams, OpsBuf, OpsBuffer, OpsTape,
        kv::{LayerCache, PrefillStage, kv_mode_id},
    },
};
pub(crate) use eagle::Eagle;
use loopres::LoopRes;
use serde::Deserialize;
use serde_json::Value;

pub(crate) const HEAD: &str = "model.embed_tokens";
pub(crate) const IM_END: u32 = 124900;
pub(crate) const SHARED_BYTES: usize = 4096 << 20;
const CHUNK: usize = 128;
const VERIFY_ROWS: usize = 16;
const SPLITS: usize = 32;

#[derive(Clone, Copy, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Conv,
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    sliding_window: usize,
    norm_eps: f32,
    layer_types: Vec<Kind>,
}

impl Config {
    fn parse(t: &Value) -> Result<Self, String> {
        let cfg: Self =
            serde_json::from_value(t.clone()).map_err(|e| format!("lfm3 config: {e}"))?;
        let (d, h, nq, nk) = (
            cfg.hidden_size,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        );
        if !(1..=128).contains(&nq)
            || nk == 0
            || !nq.is_multiple_of(nk)
            || !(4..=128).contains(&h)
            || !h.is_multiple_of(4)
            || d != h * nq
            || !(4..=65536).contains(&cfg.intermediate_size)
            || !cfg.intermediate_size.is_multiple_of(4)
            || !(1..=512).contains(&cfg.num_hidden_layers)
            || cfg.layer_types.len() != cfg.num_hidden_layers
            || !(1..=262144).contains(&cfg.max_position_embeddings)
            || !(1..=262144).contains(&cfg.sliding_window)
            || !cfg.norm_eps.is_finite()
            || cfg.norm_eps <= 0.0
        {
            return Err("lfm3: invalid decoder dimensions or layer_types".into());
        }
        if t["tie_word_embeddings"] != true
            || t["use_sandwich_norm"] != true
            || t.get("conv_bias").is_some_and(|v| v != false)
            || t.get("conv_L_cache").is_some_and(|v| v != 7)
            || t.get("use_attention_gate").is_some_and(|v| v != true)
            || t.get("attention_bias").is_some_and(|v| v != false)
        {
            return Err("lfm3 requires tied embeddings, sandwich norms, gated attention and bias-free width-7 convolution".into());
        }
        for (name, theta, frac) in [
            ("sliding_attention", 10000., 1.),
            ("full_attention", 1000000., 0.5),
        ] {
            let rope = &t["rope_parameters"][name];
            if rope["rope_theta"].as_f64() != Some(theta)
                || rope
                    .get("partial_rotary_factor")
                    .map_or(Some(1.), Value::as_f64)
                    != Some(frac)
                || rope.get("rope_type").is_some_and(|v| {
                    v != "default" && !(name == "full_attention" && v == "proportional")
                })
            {
                return Err(format!("lfm3: unsupported {name} rotary parameters"));
            }
        }
        if cfg.num_hidden_layers == 24 {
            for (i, &kind) in cfg.layer_types.iter().enumerate() {
                let expected = if i == 0 || i % 2 == 1 {
                    Kind::Conv
                } else if i % 4 == 0 {
                    Kind::SlidingAttention
                } else {
                    Kind::FullAttention
                };
                if kind != expected {
                    return Err(format!("lfm3: expected {expected:?} at layer {i}"));
                }
            }
        }
        Ok(cfg)
    }
}

enum AttentionCache {
    Resident(LayerCache),
    Demand(Box<crate::demandkv::Layer>),
}

#[expect(clippy::large_enum_variant)]
enum Operator {
    Conv {
        input: NativeProjection,
        kernel: OpsBuffer,
        history: OpsBuffer,
    },
    Attention {
        q: NativeProjection,
        k: NativeProjection,
        v: NativeProjection,
        gate: NativeProjection,
        q_norm: OpsBuffer,
        k_norm: OpsBuffer,
        window: usize,
        cache: AttentionCache,
    },
}
struct Layer {
    op: Operator,
    out: NativeProjection,
    op_norm: OpsBuffer,
    post_op: OpsBuffer,
    ffn_norm: OpsBuffer,
    post_ffn: OpsBuffer,
    w1: NativeProjection,
    w2: NativeProjection,
    w3: NativeProjection,
}

// Compute sin/cos once per position for all layers. Metal fast trigonometry
// loses precision for large angles. Zero-frequency pairs keep the tail intact.
struct Rotary {
    frequencies: Vec<f32>,
    table: OpsBuffer,
}

impl Rotary {
    fn new(gpu: &Linear, h: usize, sliding: bool) -> Result<Self, String> {
        let (theta, pairs) = if sliding {
            (10000f32, h / 2)
        } else {
            (1000000f32, h / 4)
        };
        let mut frequencies = vec![0.; h / 2];
        for (i, f) in frequencies[..pairs].iter_mut().enumerate() {
            *f = 1. / theta.powf((2 * i) as f32 / h as f32);
        }
        Ok(Self {
            frequencies,
            table: OpsBuffer::new(gpu, CHUNK * h * 4, true)?,
        })
    }
    fn fill(&mut self, pos: usize, n: usize) {
        let half = self.frequencies.len();
        let data = self.table.as_mut_slice::<[f32; 2]>(n * half);
        for (t, row) in data.chunks_mut(half).enumerate() {
            for (sc, &freq) in row.iter_mut().zip(&self.frequencies) {
                let (s, c) = ((pos + t) as f32 * freq).sin_cos();
                *sc = [s, c];
            }
        }
    }
}

struct Scratch {
    accepted: usize,
    verifying: bool,
    sliding: Rotary,
    full: Rotary,
    x: OpsBuffer,
    norm: OpsBuffer,
    branch: OpsBuffer,
    q_or_conv: OpsBuffer,
    k: OpsBuffer,
    v: OpsBuffer,
    gate: OpsBuffer,
    mixed: OpsBuffer,
    left: OpsBuffer,
    right: OpsBuffer,
    half: OpsBuffer,
    sum: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
}

impl Scratch {
    fn new(gpu: &Linear, cfg: &Config, demand: bool) -> Result<Self, String> {
        let d = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let rows = |width| OpsBuffer::new(gpu, CHUNK * width * 4, false);
        Ok(Self {
            accepted: 0,
            verifying: false,
            sliding: Rotary::new(gpu, cfg.head_dim, true)?,
            full: Rotary::new(gpu, cfg.head_dim, false)?,
            x: OpsBuffer::new(gpu, CHUNK * d * 4, true)?,
            norm: OpsBuffer::new(gpu, CHUNK * d * 4, true)?,
            branch: rows(d)?,
            q_or_conv: OpsBuffer::new(gpu, CHUNK * 3 * d * 4, demand)?,
            k: OpsBuffer::new(gpu, CHUNK * kv * 4, demand)?,
            v: OpsBuffer::new(gpu, CHUNK * kv * 4, demand)?,
            gate: rows(cfg.num_attention_heads)?,
            mixed: OpsBuffer::new(gpu, CHUNK * d * 4, demand)?,
            left: rows(f)?,
            right: rows(f)?,
            half: OpsBuffer::new(gpu, CHUNK * d.max(f) * 2, false)?,
            sum: rows(d.max(f).div_ceil(64))?,
            part_ml: OpsBuffer::new(gpu, 16 * cfg.num_attention_heads * SPLITS * 8, false)?,
            part_o: OpsBuffer::new(gpu, 16 * d * SPLITS * 4, false)?,
        })
    }
}

pub(crate) struct Lfm3 {
    cfg: Config,
    layers: Vec<Layer>,
    recurrence: Option<LoopRes>,
    taps: Option<eagle::Taps>,
    final_norm: OpsBuffer,
    scratch: Scratch,
    tape: OpsTape,
    embeddings: Vec<f32>,
}

fn upload(gpu: &Linear, data: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, std::mem::size_of_val(data), true)?;
    buf.as_mut_slice(data.len()).copy_from_slice(data);
    Ok(buf)
}

impl Lfm3 {
    pub(crate) fn new(
        c: &Checkpoint,
        prefill: Option<std::rc::Rc<std::cell::Cell<usize>>>,
    ) -> Result<Self, String> {
        let cfg = Config::parse(c.text())?;
        let d = cfg.hidden_size;
        let h = cfg.head_dim;
        let kv = h * cfg.num_key_value_heads;
        let f = cfg.intermediate_size;
        let gpu = c.gpu()?;
        let proj = |base: &str, rows, cols| {
            let m = c.inspect_matrix(base)?;
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!(
                    "{base}: expected [{rows}, {cols}], found [{}, {}]",
                    m.rows, m.width
                ));
            }
            let m = c.projection_matrix(base, None)?;
            if m.packed.is_none() {
                return Err(format!(
                    "lfm3: could not fit {base} in shared Metal cache, increase --shared-cache-mib"
                ));
            }
            NativeProjection::matrix(&m)
        };
        let norm = |base: &str, len| {
            let name = format!("{base}.weight");
            if c.shape(&name)? != [len] {
                return Err(format!("{name}: expected [{len}]"));
            }
            upload(gpu, &c.values(&name)?)
        };
        proj(HEAD, cfg.vocab_size, d)?;
        let final_norm = norm("model.embedding_norm", d)?;
        let recurrence = LoopRes::new(c, &cfg)?;
        // Projections are cached by physical name. Histories belong to each visit.
        let mut visits: Vec<_> = (0..cfg.num_hidden_layers).collect();
        if let Some(lp) = &recurrence {
            let core = lp.edge..cfg.num_hidden_layers - lp.edge;
            visits.splice(core.clone(), core.clone().chain(core.clone()).chain(core));
        }
        let mut demand = if let (Some(plan), Some(prefill)) = (&c.demandkv, prefill) {
            let names: Vec<_> = visits
                .iter()
                .filter(|&&i| cfg.layer_types[i] == Kind::FullAttention)
                .map(|i| format!("model.layers.{i}.self_attn"))
                .collect();
            plan.load(
                c,
                crate::demandkv::Shape {
                    nq: cfg.num_attention_heads,
                    nk: cfg.num_key_value_heads,
                    d: h,
                    pairs: h / 4,
                    stride: h / 2,
                    theta: 1e6,
                    long: cfg.max_position_embeddings > 131072,
                },
                &names,
                prefill,
            )?
        } else {
            Vec::new()
        }
        .into_iter();
        let mut layers = Vec::new();
        for i in visits {
            let kind = cfg.layer_types[i];
            let p = format!("model.layers.{i}");
            let (op, out) = if kind == Kind::Conv {
                let name = format!("{p}.conv.conv.weight");
                let shape = c.shape(&name)?;
                if shape != [d, 1, 7] && shape != [d, 7, 1] {
                    return Err(format!("{name}: invalid depthwise filter {shape:?}"));
                }
                let history = OpsBuffer::new(gpu, (6 + VERIFY_ROWS) * d * 4, false)?;
                (
                    Operator::Conv {
                        input: proj(&format!("{p}.conv.in_proj"), 3 * d, d)?,
                        kernel: upload(gpu, &c.values(&name)?)?,
                        history,
                    },
                    proj(&format!("{p}.conv.out_proj"), d, d)?,
                )
            } else {
                let a = format!("{p}.self_attn");
                let window = if kind == Kind::SlidingAttention {
                    cfg.sliding_window
                } else {
                    0
                };
                (
                    Operator::Attention {
                        q: proj(&format!("{a}.q_proj"), d, d)?,
                        k: proj(&format!("{a}.k_proj"), kv, d)?,
                        v: proj(&format!("{a}.v_proj"), kv, d)?,
                        gate: proj(&format!("{a}.gate_proj"), cfg.num_attention_heads, d)?,
                        q_norm: norm(&format!("{a}.q_norm"), h)?,
                        k_norm: norm(&format!("{a}.k_norm"), h)?,
                        window,
                        cache: if window == 0 && c.demandkv.is_some() {
                            let paged = demand.next().ok_or("missing DemandKV layer")?;
                            AttentionCache::Demand(Box::new(paged))
                        } else {
                            AttentionCache::Resident(LayerCache::new(
                                gpu,
                                cfg.num_key_value_heads,
                                h,
                                window,
                                match c.kv_cache() {
                                    crate::KvCacheMode::Fp32 => crate::ops::kv::KV_FP32,
                                    mode => kv_mode_id(mode),
                                },
                                CHUNK,
                            )?)
                        },
                    },
                    proj(&format!("{a}.o_proj"), d, d)?,
                )
            };
            layers.push(Layer {
                op,
                out,
                op_norm: norm(&format!("{p}.operator_norm"), d)?,
                post_op: norm(&format!("{p}.post_operator_norm"), d)?,
                ffn_norm: norm(&format!("{p}.ffn_norm"), d)?,
                post_ffn: norm(&format!("{p}.post_ffn_norm"), d)?,
                w1: proj(&format!("{p}.feed_forward.w1"), f, d)?,
                w2: proj(&format!("{p}.feed_forward.w2"), d, f)?,
                w3: proj(&format!("{p}.feed_forward.w3"), f, d)?,
            });
        }
        let histories: Vec<_> = layers
            .iter()
            .filter_map(|l| match &l.op {
                Operator::Conv { history, .. } => Some(history),
                _ => None,
            })
            .collect();
        OpsBuffer::zero_many(gpu, &histories);
        Ok(Self {
            scratch: Scratch::new(gpu, &cfg, c.demandkv.is_some())?,
            cfg,
            layers,
            recurrence,
            taps: None,
            final_norm,
            tape: OpsTape::with_temperature(c.global_temperature()),
            embeddings: Vec::new(),
        })
    }

    pub(crate) fn forward(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        mut pos: usize,
        verify: bool,
    ) -> Result<&[f32], String> {
        if verify && tokens.len() > VERIFY_ROWS {
            return Err("oversized verification window".into());
        }
        let gpu = c.gpu()?;
        let d = self.cfg.hidden_size;
        let s = &mut self.scratch;
        let tape = &mut self.tape;
        let end = pos + tokens.len();
        let mut stage = if c.demandkv.is_some() && tokens.len() > 1 {
            Some(PrefillStage::new(
                gpu,
                end,
                self.cfg.num_key_value_heads * self.cfg.head_dim,
            )?)
        } else {
            None
        };
        s.verifying = verify;
        let output_rows = if verify { tokens.len() } else { 1 };
        for chunk in tokens.chunks(CHUNK) {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let n = chunk.len();
            self.embeddings.clear();
            for &id in chunk {
                c.row_into(HEAD, id as usize, &mut self.embeddings)?;
            }
            s.x.as_mut_slice(n * d).copy_from_slice(&self.embeddings);
            s.sliding.fill(pos, n);
            s.full.fill(pos, n);
            tape.clear();
            let visits = self.layers.len();
            for (i, layer) in self.layers.iter_mut().enumerate() {
                if let Operator::Attention {
                    cache: AttentionCache::Resident(cache),
                    ..
                } = &mut layer.op
                {
                    cache.ensure_cap(gpu, pos + n, pos)?;
                }
                let core = self
                    .recurrence
                    .as_ref()
                    .filter(|lp| i >= lp.edge && i < visits - lp.edge);
                let read = core.map(|lp| (lp, 2 * (i - lp.edge)));
                layer.record(gpu, tape, s, &self.cfg, pos, n, read, stage.as_mut())?;
                if pos + n == end {
                    if let Some(taps) = &self.taps {
                        let src = read.map_or(s.x.as_buf(), |(lp, j)| lp.output(j + 1));
                        taps.capture(tape, i, src, n, verify);
                    }
                }
                if let Some((lp, j)) = read {
                    if i + 1 == visits - lp.edge {
                        lp.read(tape, j + 2, s.x.as_buf(), n);
                    }
                }
            }
            pos += n;
            if pos == end {
                tape.rms_norm(
                    s.x.at((n - output_rows) * d * 4),
                    None,
                    Some(self.final_norm.as_buf()),
                    s.norm.as_buf(),
                    output_rows,
                    d,
                    self.cfg.norm_eps,
                    0.,
                );
            }
            tape.execute(gpu, &[])?;
            s.accepted = 0;
        }
        Ok(s.norm.as_slice::<f32>(d * output_rows))
    }
}

impl Layer {
    #[expect(clippy::too_many_arguments)]
    fn record(
        &mut self,
        gpu: &Linear,
        tape: &mut OpsTape,
        s: &mut Scratch,
        cfg: &Config,
        pos: usize,
        n: usize,
        read: Option<(&LoopRes, usize)>,
        stage: Option<&mut PrefillStage>,
    ) -> Result<(), String> {
        let d = cfg.hidden_size;
        let eps = cfg.norm_eps;
        let x = s.x.as_buf();
        let norm = s.norm.as_buf();
        let branch = s.branch.as_buf();
        let qbuf = s.q_or_conv.as_buf();
        let mixed = s.mixed.as_buf();
        let project = |t: &mut OpsTape, p: NativeProjection, input: OpsBuf, out: OpsBuf| {
            if p.bf16_dense_raw().is_some() {
                return t.project_bf16_fp32(p, input, out, n);
            }
            t.project(p, input, s.half.as_buf(), s.sum.as_buf(), out, n, false)
        };
        if let Some((lp, j)) = read {
            lp.read(tape, j, x, n);
        }
        tape.rms_norm(x, None, Some(self.op_norm.as_buf()), norm, n, d, eps, 0.);
        match &mut self.op {
            Operator::Conv {
                input,
                kernel,
                history,
            } => {
                project(tape, *input, norm, qbuf);
                tape.lfm3_conv(qbuf, kernel.as_buf(), history.as_buf(), mixed, n, d, s.accepted, s.verifying);
            }
            Operator::Attention {
                q,
                k,
                v,
                gate,
                q_norm,
                k_norm,
                window,
                cache,
            } => {
                let (nq, nk, h) = (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                );
                let (kb, vb, gb) = (s.k.as_buf(), s.v.as_buf(), s.gate.as_buf());
                for (p, out) in [(*q, qbuf), (*k, kb), (*v, vb), (*gate, gb)] {
                    project(tape, p, norm, out);
                }
                let rope = if *window > 0 { &s.sliding } else { &s.full };
                for (buf, gamma, heads) in [(qbuf, q_norm, nq), (kb, k_norm, nk)] {
                    tape.qk_norm_rope_table(
                        buf,
                        Some(gamma.as_buf()),
                        false,
                        None,
                        n,
                        heads,
                        h,
                        pos,
                        eps,
                        0.,
                        Some(rope.table.as_buf()),
                    );
                }
                let mut params = OpsAttnParams {
                    count: n as u32,
                    base_pos: pos as u32,
                    nq: nq as u32,
                    nk: nk as u32,
                    head_dim: h as u32,
                    kv_cap: 0,
                    sliding: *window as u32,
                    d_rel: 0,
                    rel_extent: 0,
                    has_sink: 0,
                    has_gate: 0,
                    kv_int8: 0,
                    scale: 1. / (h as f32).sqrt(),
                    splits: SPLITS as u32,
                    k_clip_thresh: 0.,
                    v_norm_eps: 0.,
                };
                let buffers = match cache {
                    AttentionCache::Resident(cache) => {
                        params.kv_cap = cache.kv_cap as u32;
                        params.kv_int8 = cache.kv_mode;
                        let (kc, vc) = (cache.k_cache.as_buf(), cache.v_cache.as_buf());
                        let ks = cache.k_scales.as_ref().map(OpsBuffer::as_buf);
                        let vs = cache.v_scales.as_ref().map(OpsBuffer::as_buf);
                        tape.kv_write(kb, vb, kc, vc, ks, vs, params);
                        Some((kc, vc, ks, vs))
                    }
                    AttentionCache::Demand(paged) => {
                        // The tape also consumes the prior layer's staging
                        // buffers. Wait before CPU access or reuse.
                        tape.execute(gpu, &[])?;
                        tape.clear();
                        let count = n * nk * h;
                        paged.append(pos, s.k.as_slice(count), s.v.as_slice(count))?;
                        if let Some(stage) = stage {
                            if paged.needs_query(pos + n) {
                                let mut q =
                                    s.q_or_conv.as_slice::<f32>(n * d)[(n - 1) * d..].to_vec();
                                tape.temperature.scale(pos + n - 1, &mut q);
                                paged.profile(&q)?;
                            }
                            let len = (pos + n) * nk * h;
                            paged.stage(stage.k.as_mut_slice(len), stage.v.as_mut_slice(len));
                            params.kv_cap = stage.capacity as u32;
                            Some((stage.k.as_buf(), stage.v.as_buf(), None, None))
                        } else {
                            tape.temperature.scale(pos, s.q_or_conv.as_mut_slice(d));
                            let query = s.q_or_conv.as_slice(d);
                            if !paged.record_decode(gpu, tape, query, qbuf, mixed)? {
                                paged.attend(query, s.mixed.as_mut_slice(d))?;
                            }
                            None
                        }
                    }
                };
                if let Some((kc, vc, ks, vs)) = buffers {
                    tape.attn_flash(
                        qbuf,
                        kc,
                        vc,
                        ks,
                        vs,
                        None,
                        None,
                        None,
                        None,
                        mixed,
                        Some(s.part_ml.as_buf()),
                        Some(s.part_o.as_buf()),
                        params,
                    );
                }
                tape.sigmoid_gate_mul(mixed, gb, n * d, h);
            }
        }
        project(tape, self.out, mixed, branch);
        if let Some((lp, j)) = read {
            lp.write(tape, j, branch, self.post_op.as_buf(), n, eps);
            lp.read(tape, j + 1, x, n);
            tape.rms_norm(x, None, Some(self.ffn_norm.as_buf()), norm, n, d, eps, 0.);
        } else {
            tape.norm_resid_norm(
                branch,
                x,
                self.post_op.as_buf(),
                Some(self.ffn_norm.as_buf()),
                Some(norm),
                n,
                d,
                eps,
                eps,
            );
        }
        let (left, right) = (s.left.as_buf(), s.right.as_buf());
        project(tape, self.w1, norm, left);
        project(tape, self.w3, norm, right);
        tape.swiglu_mul(left, right, left, n * cfg.intermediate_size);
        project(tape, self.w2, left, branch);
        if let Some((lp, j)) = read {
            lp.write(tape, j + 1, branch, self.post_ffn.as_buf(), n, eps);
        } else {
            tape.norm_resid_norm(
                branch,
                x,
                self.post_ffn.as_buf(),
                None,
                None,
                n,
                d,
                eps,
                eps,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
