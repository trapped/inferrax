//! Dense Metal attention for paged global layers without a resident fused
//! block. Projection jobs still use the checkpoint's normal weight transforms.
use super::{FullConfig, prepare_query, rms, rotate, sigmoid, width};
use crate::{
    Checkpoint, demandkv,
    ops::{OpsAttnParams, OpsBuffer, OpsTape, kv::PrefillStage},
};

pub(super) fn prefill(
    c: &Checkpoint,
    cfg: &FullConfig,
    base: &str,
    xs: &[&[f32]],
    pos: usize,
    layer: &mut demandkv::Layer,
    offset: f32,
) -> Result<Vec<Vec<f32>>, String> {
    let gpu = c.gpu()?;
    let (n, d) = (xs.len(), cfg.d);
    let qw = c.values(&format!("{base}.q_norm.weight"))?;
    let kw = c.values(&format!("{base}.k_norm.weight"))?;
    width("q_norm", &qw, d)?;
    width("k_norm", &kw, d)?;
    let names = ["q", "k", "v", "o"].map(|p| format!("{base}.{p}_proj"));
    let mut biases = Vec::new();
    if cfg.attention_bias {
        for name in &names {
            biases.push(c.values(&format!("{name}.bias"))?);
        }
    }
    let project = |i: usize, inputs: &[&[f32]]| -> Result<Vec<Vec<f32>>, String> {
        let mut rows = Vec::new();
        for group in inputs.chunks(8) {
            let jobs: Vec<_> = group
                .iter()
                .map(|&x| (names[i].as_str(), None, x))
                .collect();
            rows.extend(c.project_many(&jobs)?);
        }
        if let Some(b) = biases.get(i) {
            for row in &mut rows {
                width(&names[i], b, row.len())?;
                for (v, b) in row.iter_mut().zip(b) {
                    *v += b;
                }
            }
        }
        Ok(rows)
    };
    let mut qg = project(0, xs)?;
    let mut k = project(1, xs)?;
    let v = project(2, xs)?;
    let qw_row = cfg.nq * d;
    let mut q = OpsBuffer::new(gpu, n * qw_row * 4, true)?;
    let mut mixed = OpsBuffer::new(gpu, n * qw_row * 4, true)?;
    for (t, row) in q
        .as_mut_slice::<f32>(n * qw_row)
        .chunks_exact_mut(qw_row)
        .enumerate()
    {
        width("q_proj", &qg[t], cfg.q_width)?;
        width("k_proj", &k[t], cfg.kv_width)?;
        width("v_proj", &v[t], cfg.kv_width)?;
        row.copy_from_slice(&prepare_query(&mut qg[t], cfg, &qw, offset, pos + t));
        for h in k[t].chunks_exact_mut(d) {
            rms(h, &kw, cfg.eps, offset);
            rotate(h, cfg.rotary, cfg.theta, pos + t);
        }
    }
    layer.append(pos, &k.concat(), &v.concat())?;
    if layer.needs_query(pos + n) {
        let mut last = q.as_slice::<f32>(n * qw_row)[(n - 1) * qw_row..].to_vec();
        cfg.temperature.scale(pos + n - 1, &mut last);
        layer.profile(&last)?;
    }
    let len = (pos + n) * cfg.kv_width;
    let mut stage = PrefillStage::new(gpu, pos + n, cfg.kv_width)?;
    layer.stage(stage.k.as_mut_slice(len), stage.v.as_mut_slice(len));
    let mut tape = OpsTape::with_temperature(cfg.temperature);
    tape.attn_flash(
        q.as_buf(),
        stage.k.as_buf(),
        stage.v.as_buf(),
        None,
        None,
        None,
        None,
        None,
        None,
        mixed.as_buf(),
        None,
        None,
        OpsAttnParams {
            count: n as u32,
            base_pos: pos as u32,
            nq: cfg.nq as u32,
            nk: cfg.nk as u32,
            head_dim: d as u32,
            kv_cap: stage.capacity as u32,
            sliding: 0,
            d_rel: 0,
            rel_extent: 0,
            has_sink: 0,
            has_gate: 0,
            kv_int8: 0,
            scale: (d as f32).sqrt().recip(),
            splits: 1,
            k_clip_thresh: 0.,
            v_norm_eps: 0.,
        },
    );
    tape.execute(gpu, &[])?;
    let out = mixed.as_mut_slice::<f32>(n * qw_row);
    for (row, packed) in out.chunks_exact_mut(qw_row).zip(qg) {
        for (head, g) in row.chunks_exact_mut(d).zip(packed.chunks_exact(cfg.stride)) {
            for (x, a) in head.iter_mut().zip(&g[d..]) {
                *x *= sigmoid(*a);
            }
        }
    }
    project(3, &out.chunks_exact(qw_row).collect::<Vec<_>>())
}
