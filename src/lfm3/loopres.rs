//! Temper LoopRes. Keys address individual sublayer outputs. Within a block
//! only its running sum is live, so three passes need seven activation buffers.
use super::{CHUNK, Config, upload};
use crate::{
    Checkpoint,
    ops::{OpsBuf, OpsBuffer, OpsTape},
};

struct Read {
    sources: Vec<usize>,
    params: OpsBuffer,
    block: usize,
    extend: bool,
}

pub(super) struct LoopRes {
    pub edge: usize,
    nodes: Vec<OpsBuffer>,
    reads: Vec<Read>,
    dim: usize,
}

impl LoopRes {
    pub fn new(c: &Checkpoint, cfg: &Config) -> Result<Option<Self>, String> {
        let Some(passes) = c.config.get("temper_loop_passes") else {
            return Ok(None);
        };
        let edge = cfg.num_hidden_layers / 4;
        let core = cfg.num_hidden_layers - 2 * edge;
        if passes != 3 || core < 2 {
            return Err("lfm3: expected three LoopRes passes over at least two core layers".into());
        }
        let width = 2 * core;
        let split = 2 * (core / 2);
        let count = 3 * width + 1;
        let d = cfg.hidden_size;
        let rows = 3 * count + width + 1;
        // Temper exports the recurrent weights under the model namespace.
        let name = if c.has("model.loopres.weight") {
            "model.loopres.weight"
        } else {
            "loopres.weight"
        };
        if c.shape(name)? != [rows, d] {
            return Err(format!("{name}: expected [{rows}, {d}]"));
        }
        let phi = c.values(name)?;
        let row = |i: usize| &phi[i * d..(i + 1) * d];
        let gpu = c.gpu()?;
        let mut reads = Vec::with_capacity(count);
        for j in 0..count {
            let exit = j + 1 == count;
            let pass = if exit { 2 } else { j / width };
            let start = pass * width;
            let local = j - start;
            let block = 2 * pass + 1 + usize::from(local >= split);
            let extend = local != 0 && local != split && !exit;
            // Each pair identifies a key row and its corresponding activation buffer.
            let mut ids = vec![(0, 0)];
            if pass > 0 {
                ids.extend([(start - width + split, 2 * pass - 1), (start, 2 * pass)]);
            }
            if local >= split {
                ids.push((start + split, 2 * pass + 1));
            }
            if extend || exit {
                ids.push((j, block));
            }
            let q = row(count + 2 * j);
            let content = row(count + 2 * j + 1);
            let scale = row(3 * count + local);
            let mut params = vec![0.; 5];
            for (i, &(key, _)) in ids.iter().enumerate() {
                params[i] = q.iter().zip(row(key)).map(|(x, y)| x * y).sum();
            }
            params.extend(content.iter().zip(scale).map(|(x, y)| x * y));
            reads.push(Read {
                sources: ids.into_iter().map(|(_, slot)| slot).collect(),
                params: upload(gpu, &params)?,
                block,
                extend,
            });
        }
        let nodes = (0..7)
            .map(|_| OpsBuffer::new(gpu, CHUNK * d * 4, false))
            .collect::<Result<_, _>>()?;
        Ok(Some(Self {
            edge,
            nodes,
            reads,
            dim: d,
        }))
    }

    pub fn read(&self, tape: &mut OpsTape, j: usize, x: OpsBuf, n: usize) {
        if j == 0 {
            tape.copy_buf(x, self.nodes[0].as_buf(), n * self.dim * 4);
        }
        let r = &self.reads[j];
        let mut src = [OpsBuf::NULL; 5];
        for (buf, &id) in src.iter_mut().zip(&r.sources) {
            *buf = self.nodes[id].as_buf();
        }
        tape.loop_read(&src[..r.sources.len()], r.params.as_buf(), x, n, self.dim);
    }

    pub fn output(&self, j: usize) -> OpsBuf {
        self.nodes[self.reads[j].block].as_buf()
    }

    pub fn write(
        &self,
        tape: &mut OpsTape,
        j: usize,
        branch: OpsBuf,
        post: OpsBuf,
        n: usize,
        eps: f32,
    ) {
        let r = &self.reads[j];
        let node = self.output(j);
        if r.extend {
            tape.norm_resid_norm(branch, node, post, None, None, n, self.dim, eps, eps);
        } else {
            tape.rms_norm(branch, None, Some(post), node, n, self.dim, eps, 0.);
        }
    }
}
