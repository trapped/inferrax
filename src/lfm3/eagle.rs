//! Optional Temper Eagle head. Shared weights, private last-token taps.
// The draft consumes the pending token and rolls its own hidden state forward.
use super::{HEAD, Lfm3, Operator};
use crate::{
    Checkpoint,
    ops::{OpsBuf, OpsBuffer, OpsTape},
    qwen::norm,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Spec {
    model_type: String,
    hidden_size: usize,
    target_hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    tap_layers: Vec<usize>,
    block_size: usize,
}

pub(crate) struct Eagle {
    spec: Spec,
    weights: Box<Checkpoint>,
}

impl Checkpoint {
    /// Attach an already opened Temper Eagle export to an LFM3 target.
    pub fn attach_temper_eagle(&mut self, mut draft: Checkpoint) -> Result<(), String> {
        let s: Spec = serde_json::from_value(draft.text().clone())
            .map_err(|e| format!("Temper Eagle config: {e}"))?;
        let t = self.text();
        let d = s.hidden_size;
        if t["model_type"] != "lfm3"
            || s.model_type != "temper_eagle"
            || s.block_size != 1
            || t["hidden_size"] != s.target_hidden_size
            || t["vocab_size"] != s.vocab_size
            || !(4..=4096).contains(&d)
            || !matches!(s.num_hidden_layers, 1 | 2 | 4)
            || s.tap_layers.is_empty()
            || s.tap_layers.windows(2).any(|p| p[0] >= p[1])
            || s.tap_layers
                .iter()
                .any(|&i| i >= t["num_hidden_layers"].as_u64().unwrap_or(0) as usize)
        {
            return Err("incompatible Temper Eagle draft or layer taps".into());
        }
        let matrix = |name: &str, rows, cols| -> Result<(), String> {
            let m = draft.inspect_matrix(name)?;
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!("invalid Temper Eagle matrix {name}"));
            }
            Ok(())
        };
        matrix(
            "fusion",
            d,
            s.tap_layers
                .len()
                .checked_mul(s.target_hidden_size)
                .ok_or("tap width overflow")?,
        )?;
        matrix("embed_tokens", s.vocab_size, d)?;
        for i in 0..s.num_hidden_layers {
            let p = format!("layers.{i}.mlp");
            matrix(&format!("{p}.gate_proj"), 2 * d, d)?;
            matrix(&format!("{p}.up_proj"), 2 * d, d)?;
            matrix(&format!("{p}.down_proj"), d, 2 * d)?;
        }
        draft.set_shared_cache_bytes(512 << 20);
        self.eagle = Some(Eagle {
            spec: s,
            weights: Box::new(draft),
        });
        Ok(())
    }
}

impl Eagle {
    fn propose(&self, features: &[f32], mut token: u32, limit: usize) -> Result<Vec<u32>, String> {
        let c = &self.weights;
        let mut taps = features.to_vec();
        for row in taps.chunks_mut(self.spec.target_hidden_size) {
            let rms = (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + 1e-6).sqrt();
            for x in row {
                *x /= rms;
            }
        }
        let mut prior = c.linear("fusion", &taps)?;
        let scale = (self.spec.hidden_size as f32).sqrt().recip();
        let mut ids = Vec::new();
        for _ in 0..limit {
            let mut x = c.row("embed_tokens", token as usize)?;
            for (v, f) in x.iter_mut().zip(&prior) {
                *v += f * scale;
            }
            for i in 0..self.spec.num_hidden_layers {
                let p = format!("layers.{i}");
                let z = norm(c, &format!("{p}.post_attention_layernorm"), &x, 1e-6, 0.)?;
                let [mut gate, up] = c.linears(
                    [format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
                    &z,
                )?;
                for (g, u) in gate.iter_mut().zip(up) {
                    *g = *g * u / (1. + (-*g).exp());
                }
                let y = c.linear(&format!("{p}.mlp.down_proj"), &gate)?;
                for (v, f) in x.iter_mut().zip(y) {
                    *v += f;
                }
            }
            prior = norm(c, "norm", &x, 1e-6, 0.)?;
            token = c.greedy_head("embed_tokens", self.spec.vocab_size, &[&prior])?[0];
            ids.push(token);
            if token == super::IM_END {
                break;
            }
        }
        Ok(ids)
    }
}

pub(super) struct Taps {
    visits: Vec<usize>,
    values: OpsBuffer,
    dim: usize,
}
impl Taps {
    pub fn capture(&self, tape: &mut OpsTape, visit: usize, src: OpsBuf, n: usize) {
        if let Ok(i) = self.visits.binary_search(&visit) {
            let bytes = self.dim * 4;
            tape.copy_buf(src.at((n - 1) * bytes), self.values.at(i * bytes), bytes);
        }
    }
}

impl Lfm3 {
    pub(crate) fn enable_eagle(&mut self, c: &Checkpoint) -> Result<(), String> {
        let Some(e) = &c.eagle else { return Ok(()) };
        let dim = self.cfg.hidden_size;
        // LoopRes exposes the final pass for each physical core layer.
        let mut visits = e.spec.tap_layers.clone();
        if let Some(lp) = &self.recurrence {
            for i in &mut visits {
                if *i >= lp.edge {
                    *i += self.layers.len() - self.cfg.num_hidden_layers;
                }
            }
        }
        let values = OpsBuffer::new(c.gpu()?, visits.len() * dim * 4, true)?;
        self.taps = Some(Taps {
            visits,
            values,
            dim,
        });
        Ok(())
    }
    pub(crate) fn propose(
        &self,
        c: &Checkpoint,
        anchor: u32,
        limit: usize,
    ) -> Result<Vec<u32>, String> {
        let (Some(t), Some(e)) = (&self.taps, &c.eagle) else {
            return Ok(vec![]);
        };
        e.propose(
            t.values.as_slice(t.dim * t.visits.len()),
            anchor,
            limit.min(15),
        )
    }

    pub(crate) fn verify(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        if tokens.len() > 16 {
            return Err("LFM3 verification supports at most 15 drafts".into());
        }
        // Absolute KV positions hide a rejected suffix. The sliding ring has
        // CHUNK extra slots, so a trial cannot overwrite any live prefix.
        // Restore only the convolution histories and replay the accepted inputs.
        let d = self.cfg.hidden_size;
        let mut save = OpsTape::default();
        let mut restore = OpsTape::default();
        let mut buffers = Vec::new();
        for layer in &self.layers {
            if let Operator::Conv { history, .. } = &layer.op {
                let b = OpsBuffer::new(c.gpu()?, 6 * d * 4, false)?;
                save.copy_buf(history.as_buf(), b.as_buf(), 6 * d * 4);
                restore.copy_buf(b.as_buf(), history.as_buf(), 6 * d * 4);
                buffers.push(b);
            }
        }
        if !save.is_empty() {
            save.execute(c.gpu()?, &[])?;
        }
        let hidden = self.forward(c, tokens, pos, true)?;
        let mut ids = c.greedy_head(
            HEAD,
            self.cfg.vocab_size,
            &hidden.chunks_exact(d).collect::<Vec<_>>(),
        )?;
        let keep = 1 + ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        if keep == tokens.len() {
            return Ok((ids, 0));
        }
        ids.truncate(keep);
        if !restore.is_empty() {
            restore.execute(c.gpu()?, &[])?;
        }
        self.forward(c, &tokens[..keep], pos, false)?;
        Ok((ids, keep))
    }
}

#[test]
#[ignore = "requires a local Wave2-Best checkpoint"]
fn code1_trace() {
    let path = std::env::var("LFM_MODEL").unwrap();
    // SAFETY: benchmark requires a trusted immutable local checkpoint.
    let mut c = unsafe { Checkpoint::open(std::path::Path::new(&path)) }.unwrap();
    c.set_shared_cache_bytes(super::SHARED_BYTES);
    let mut model = Lfm3::new(&c, None).unwrap();
    let dim = model.cfg.hidden_size;
    let count = model.layers.len();
    model.taps = Some(Taps {
        visits: (0..count).collect(),
        values: OpsBuffer::new(c.gpu().unwrap(), count * dim * 4, true).unwrap(),
        dim,
    });
    let prompt = [
        3162, 2013, 26848, 93635, 98340, 4673, 360, 21744, 6915, 1394, 91391, 4263, 310, 267, 1815,
        302, 278, 9062, 3452, 22, 22679, 482, 11209, 20953, 43659, 360, 3391, 550, 24708,
    ];
    model.forward(&c, &prompt, 0, false).unwrap();
    model.forward(&c, &[360], prompt.len(), false).unwrap();
    let hidden = model.forward(&c, &[374], prompt.len() + 1, false).unwrap();
    let logits = c.linear(HEAD, &hidden).unwrap();
    eprintln!("288={:.10} 1858={:.10}", logits[288], logits[1858]);
    if let Ok(path) = std::env::var("LFM_TRACE") {
        let taps = model.taps.unwrap();
        std::fs::write(path, taps.values.as_slice::<u8>(count * dim * 4)).unwrap();
    }
    assert_eq!(crate::greedy_token(&logits).unwrap(), 288);
    // Independent float64 evaluation of the same BF16 weights and prefix.
    assert!((logits[288] - 22.825_912).abs() < 0.001);
    assert!((logits[1858] - 22.813_673).abs() < 0.001);
}
