//! Per-layer Metal decode resources. The tape is drained before the next
//! append to the same layer, including on a warm-prefix handoff.
use super::{Layer, MIN, PAGE, RECENT, lse, tail_mass};
use crate::{
    linear::{Linear, Packed},
    ops::{OpsBuf, OpsBuffer, OpsTape},
};

#[derive(Default)]
pub(super) struct Decode {
    pub(super) view: Option<Packed>,
    index: Option<OpsBuffer>,
    indexed: usize,
    sketches: Option<OpsBuffer>,
    logits: Option<OpsBuffer>,
    pooled: Option<OpsBuffer>,
    positions: Option<OpsBuffer>,
    coefficients: Option<OpsBuffer>,
    host_io: Option<OpsBuffer>,
    ids: Vec<u32>,
    scores: Vec<f32>,
}

fn reserve<'a>(
    slot: &'a mut Option<OpsBuffer>,
    gpu: &Linear,
    bytes: usize,
) -> Result<&'a mut OpsBuffer, String> {
    if slot.as_ref().is_none_or(|b| b.bytes() < bytes) {
        *slot = Some(OpsBuffer::new(gpu, bytes.next_power_of_two(), true)?);
    }
    Ok(slot.as_mut().unwrap())
}

impl Layer {
    // A calibrated router also applies learned time decay. Keep its scalar
    // implementation and use the same page allocation for both score sources.
    fn score_metal(
        &mut self,
        gpu: &Linear,
        query: &[f32],
        quota: usize,
    ) -> Result<Vec<Vec<usize>>, String> {
        let n = self.len;
        let s = self.shape;
        let state = &mut self.decode;
        let bytes = n * s.nk * size_of::<super::Index>();
        if state.index.as_ref().is_none_or(|b| b.bytes() < bytes) {
            state.indexed = 0;
        }
        let index = reserve(&mut state.index, gpu, bytes)?;
        let rows = index.as_mut_slice::<super::Index>(n * s.nk);
        for t in state.indexed..n {
            for (h, keys) in self.index.iter().enumerate() {
                rows[t * s.nk + h] = keys[t];
            }
        }
        state.indexed = n;
        let sketches = reserve(&mut state.sketches, gpu, s.nq * 64 * 4)?;
        let angles = s.angles(n - 1);
        for (g, dst) in sketches
            .as_mut_slice::<[f32; 64]>(s.nq)
            .iter_mut()
            .enumerate()
        {
            *dst = s.project(&query[g * s.d..][..s.d], None, g, &angles, None);
        }
        let logits = reserve(&mut state.logits, gpu, n * s.nq * 4)?;
        let pooled = reserve(&mut state.pooled, gpu, n * s.nk * 4)?;
        let mut tape = OpsTape::default();
        tape.demand_scores(
            [
                index.as_buf(),
                sketches.as_buf(),
                logits.as_buf(),
                pooled.as_buf(),
            ],
            s,
            n,
        );
        tape.execute(gpu, &[])?;
        let scores = logits.as_slice::<f32>(n * s.nq);
        if !scores.iter().all(|v| v.is_finite()) {
            return Err("non-finite DemandKV router score".into());
        }
        let pooled = self.decode.pooled.as_ref().unwrap().as_slice(n * s.nk);
        Ok(self.select_pages(quota, pooled))
    }

    /// Returns false for unsupported dimensions or if Metal cannot map the
    /// master. In that case the caller retains the original CPU implementation.
    pub fn record_decode(
        &mut self,
        gpu: &Linear,
        tape: &mut OpsTape,
        query: &[f32],
        q: OpsBuf,
        out: OpsBuf,
    ) -> Result<bool, String> {
        let s = self.shape;
        let n = self.len;
        if s.d > 256
            || !s.d.is_multiple_of(4)
            || self.prefilling()
            || n == 0
            || n > u32::MAX as usize / s.nk
        {
            return Ok(false);
        }
        if query.len() != s.nq * s.d || !query.iter().all(|v| v.is_finite()) {
            return Err("invalid DemandKV query".into());
        }
        if self.decode.view.is_none() {
            // SAFETY: the initialized FP16 prefix stays immutable until the
            // next append. Drop the Metal view before mutating or unmapping it.
            let bytes = unsafe { self.cold.rows().align_to::<u8>() }.1;
            self.decode.view = unsafe { gpu.wrap_readonly(bytes) };
            if self.decode.view.is_none() {
                return Ok(false);
            }
        }
        let quota = self.quotas.borrow().pages[self.number];
        let mut calibrated = None;
        let pages = if n <= quota * PAGE {
            None
        } else if self.weights.is_none() {
            Some(self.score_metal(gpu, query, quota)?)
        } else {
            let mut selected = self.select(query, quota)?;
            let pages = std::mem::take(&mut selected.pages);
            calibrated = Some(selected);
            Some(pages)
        };
        let state = &mut self.decode;
        let master = OpsBuf::from_packed(state.view.as_ref().unwrap(), 0);
        let padded = s.nq.next_multiple_of(4);
        let coeff = reserve(&mut state.coefficients, gpu, (padded + s.nk * s.d) * 4)?;
        let (blend, sum) = coeff
            .as_mut_slice::<f32>(padded + s.nk * s.d)
            .split_at_mut(padded);
        sum.copy_from_slice(&self.sum);
        blend.fill(0.);
        let ids = &mut state.ids;
        ids.clear();
        ids.resize(s.nk + 1, 0);
        let groups = s.nq / s.nk;
        let mut missing = 0.;
        for h in 0..s.nk {
            let start = ids.len();
            if let Some(pages) = &pages {
                for &page in &pages[h] {
                    let mut first = page * PAGE;
                    if quota == MIN / PAGE && page == (n - RECENT) / PAGE {
                        first = n - RECENT;
                    }
                    ids.extend(first as u32..((page + 1) * PAGE).min(n) as u32);
                }
                for (j, weight) in blend[h * groups..][..groups].iter_mut().enumerate() {
                    let g = h * groups + j;
                    let (logits, full) = if let Some(sel) = &calibrated {
                        (sel.logits[g].as_slice(), sel.full[g])
                    } else {
                        // Metal already normalized each query head in log space.
                        let scores = state.logits.as_ref().unwrap().as_slice::<f32>(n * s.nq);
                        (&scores[g * n..][..n], 0.)
                    };
                    state.scores.clear();
                    state
                        .scores
                        .extend(ids[start..].iter().map(|&i| logits[i as usize]));
                    let tail = tail_mass(lse(&state.scores), full);
                    missing += tail;
                    *weight = (0.5 * tail).clamp(0., 0.35);
                }
            } else {
                ids.extend(0..n as u32);
            }
            ids[h + 1] = (ids.len() - s.nk - 1) as u32;
        }
        let positions = reserve(&mut state.positions, gpu, ids.len() * 4)?;
        positions.as_mut_slice(ids.len()).copy_from_slice(ids);
        tape.demand_attention(
            [
                q,
                master,
                positions.as_buf(),
                coeff.as_buf(),
                coeff.at(padded * 4),
                out,
            ],
            s,
            n,
        );
        self.quotas
            .borrow_mut()
            .observe(self.number, missing / s.nq as f32);
        Ok(true)
    }

    /// Qwen's host projection path supplies a slice. Reuse shared storage for
    /// just the query and the final attended row across decode steps.
    pub fn decode_host(
        &mut self,
        gpu: &Linear,
        query: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let bytes = query.len() * 4;
        let io = reserve(&mut self.decode.host_io, gpu, bytes * 2)?;
        io.as_mut_slice(query.len()).copy_from_slice(query);
        let q = io.as_buf();
        let mut tape = OpsTape::default();
        if !self.record_decode(gpu, &mut tape, query, q, q.at(bytes))? {
            return self.attend(query, out);
        }
        tape.execute(gpu, &[])?;
        let io = self.decode.host_io.as_ref().unwrap();
        out.copy_from_slice(&io.as_slice::<f32>(query.len() * 2)[query.len()..]);
        Ok(())
    }
}
