//! ReFrame (arXiv:2612.41967, §§3–4) for synchronous Metal submission.
//! A block is one layer's contiguous interleaved K/V history for one request.
//! Reserve its full token bound at admission: active histories never move.
//! QSA indexes, Delta state and scratch buffers stay in their native pools.

use crate::{
    Checkpoint, Decoder,
    experts::ExpertCache,
    linear::{Slab, attention::KvView},
};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// None sizes shared KV for one maximum-length sequence.
    pub shared_frames: Option<usize>,
    /// Global limit across all outstanding loans.
    pub max_loans: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shared_frames: None,
            max_loans: 2,
        }
    }
}

#[derive(Clone, Copy, Default, Debug, serde::Serialize)]
pub struct Stats {
    pub frame_bytes: usize,
    pub shared_frames: usize,
    pub loan_cap: usize,
    pub expert_budget_bytes: usize,
    /// Allocated Metal slab bytes, including shared KV and loaned slabs once.
    pub arena_bytes: usize,
    pub expert_frames: usize,
    pub kv_frames: usize,
    pub transit_frames: usize,
    pub active_loans: usize,
    pub peak_loans: usize,
    pub borrowed_frames: usize,
    pub returned_frames: usize,
    pub restored_planes: usize,
    pub pressure_events: usize,
    pub live_blocks: usize,
    pub reserved_kv_bytes: usize,
    pub private_blocks_allocated: usize,
    pub shared_blocks_allocated: usize,
    pub waiting_requests: usize,
}

type RequestId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Expert,
    Kv,
    Free,
    Transit,
}

struct Frame {
    slab: Arc<Slab>,
    owner: Owner,
    generation: u64,
    live_refs: u32,
    lease: Option<RequestId>,
    // Offset -> exclusive end. Fragmented gaps are counted independently.
    occupied: BTreeMap<usize, usize>,
}

type Handle = Rc<RefCell<Frame>>;

impl Frame {
    fn new(slab: Arc<Slab>, owner: Owner) -> Handle {
        let mut frame = Self {
            slab,
            owner: Owner::Free,
            generation: 0,
            live_refs: 0,
            lease: None,
            occupied: BTreeMap::new(),
        };
        frame.transition(Owner::Free, owner, None, || Ok(())).unwrap();
        Rc::new(RefCell::new(frame))
    }

    // Serialized with engine execution. The caller has quiesced expert
    // projections/readers. A live Block protects the entire frame. Failure
    // leaves it unpublished, never accessible as half-reconstructed weights.
    fn transition(
        &mut self,
        from: Owner,
        to: Owner,
        lease: Option<RequestId>,
        materialize: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let legal = matches!(
            (from, to, lease),
            (Owner::Free, Owner::Expert | Owner::Kv, None)
                | (Owner::Expert, Owner::Kv, Some(_))
                | (Owner::Kv, Owner::Expert, None)
        );
        if !legal || self.owner != from || self.live_refs != 0 {
            return Err("invalid or pinned ReFrame transition".into());
        }
        let next = self
            .generation
            .checked_add(1)
            .ok_or("frame generation exhausted")?;
        self.owner = Owner::Transit;
        self.lease = None;
        materialize()?;
        self.lease = lease;
        self.generation = next;
        self.owner = to;
        Ok(())
    }

    fn eligible(&self, id: RequestId, generation: u64) -> bool {
        self.owner == Owner::Kv && self.generation == generation && self.lease.is_none_or(|i| i == id)
    }

    fn gaps(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let starts = std::iter::once(0).chain(self.occupied.values().copied());
        let ends = self
            .occupied
            .keys()
            .copied()
            .chain(std::iter::once(self.slab.bytes));
        starts.zip(ends)
    }

    fn capacity(&self, id: RequestId, bytes: usize) -> usize {
        if !self.eligible(id, self.generation) {
            return 0;
        }
        self.gaps().map(|(lo, hi)| (hi - lo) / bytes).sum()
    }

    fn pin(frame: &Handle, id: RequestId, generation: u64, bytes: usize) -> Option<Block> {
        let mut f = frame.borrow_mut();
        if bytes == 0 || !f.eligible(id, generation) {
            return None;
        }
        let (offset, _) = f.gaps().find(|&(lo, hi)| hi - lo >= bytes)?;
        f.live_refs = f.live_refs.checked_add(1)?;
        f.occupied.insert(offset, offset + bytes);
        Some(Block {
            frame: frame.clone(),
            id,
            generation,
            offset,
            bytes,
        })
    }
}

/// Non-cloneable pin. Owned by attention State through synchronous completion.
/// The raw view never becomes an owned/private Metal allocation.
pub(crate) struct Block {
    frame: Handle,
    id: RequestId,
    generation: u64,
    offset: usize,
    bytes: usize,
}

impl Block {
    pub(crate) fn view(&self) -> KvView {
        let f = self.frame.borrow();
        assert!(f.eligible(self.id, self.generation));
        KvView {
            buffer: f.slab.handle_ptr(),
            offset: self.offset,
            bytes: self.bytes,
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let mut f = self.frame.borrow_mut();
        assert!(f.eligible(self.id, self.generation));
        assert_eq!(f.occupied.remove(&self.offset), Some(self.offset + self.bytes));
        f.live_refs -= 1;
    }
}

// Eq. 2 counts only whole, independently bindable layer blocks.
fn prefix(demand: usize, eligible: usize, candidates: impl Iterator<Item = usize>) -> Option<usize> {
    let mut missing = demand.saturating_sub(eligible);
    if missing == 0 {
        return Some(0);
    }
    for (index, capacity) in candidates.enumerate() {
        missing = missing.saturating_sub(capacity);
        if missing == 0 {
            return Some(index + 1);
        }
    }
    None
}

fn block_bytes(stride: usize, tokens: usize, frame_bytes: usize) -> Result<usize, String> {
    stride
        .checked_mul(tokens)
        .and_then(|n| n.checked_next_multiple_of(256))
        .filter(|&n| n > 0 && n <= frame_bytes)
        .ok_or_else(|| {
            "ReFrame needs a contiguous per-layer KV block that fits in one frame. Lower --max-model-len"
                .into()
        })
}

pub(crate) struct Arena {
    shared: Vec<Handle>,
    // Slab ids are stable across eviction. Retain generations across loans.
    expert: BTreeMap<usize, Handle>,
    stats: Stats,
    stride: usize,
    layers: usize,
    next_id: RequestId,
}

impl Arena {
    pub(crate) fn new(model: &Checkpoint, decoder: &mut Decoder<'_>, config: Config) -> Result<Self, String> {
        let limit = decoder.context_limit();
        let layers = decoder.kv_layers()?;
        let stride = layers
            .first()
            .ok_or("ReFrame needs full attention layers")?
            .kv_stride();
        if layers.iter().any(|s| s.kv_stride() != stride) {
            return Err("ReFrame requires uniform KV strides".into());
        }
        if !(1..=64).contains(&config.max_loans) {
            return Err("ReFrame loan limit must be in 1..=64".into());
        }
        model.preflight_expert_slab()?;
        let mut cache = model.elastic_cache()?;
        let frame_bytes = cache.frame_bytes();
        let bytes = block_bytes(stride, limit, frame_bytes)?;
        let shared_frames = config
            .shared_frames
            .unwrap_or_else(|| layers.len().div_ceil(frame_bytes / bytes));
        if shared_frames > 1024 {
            return Err("too many ReFrame shared frames".into());
        }
        let gpu = model.gpu()?;
        let mut shared = Vec::new();
        for _ in 0..shared_frames {
            let slab = gpu
                .alloc_slab(frame_bytes)
                .ok_or("cannot allocate ReFrame shared KV slab")?;
            shared.push(Frame::new(slab, Owner::Kv));
        }
        cache.enable_elastic()?;
        Ok(Self {
            shared,
            expert: BTreeMap::new(),
            stride,
            layers: layers.len(),
            next_id: 0,
            stats: Stats {
                frame_bytes,
                shared_frames,
                loan_cap: config.max_loans,
                ..Stats::default()
            },
        })
    }

    pub(crate) fn stats(&self, cache: &ExpertCache, waiting: usize) -> Stats {
        let mut stats = self.stats;
        stats.waiting_requests = waiting;
        stats.expert_budget_bytes = cache.budget();
        stats.arena_bytes = (cache.allocated_frames() + self.shared.len()) * stats.frame_bytes;
        // The expert cache materializes slabs lazily. Slabs which have never
        // been borrowed still count toward physical ownership.
        stats.expert_frames = cache.allocated_frames() - self.expert.len();
        for handle in self.shared.iter().chain(self.expert.values()) {
            let f = handle.borrow();
            match f.owner {
                Owner::Kv => stats.kv_frames += 1,
                Owner::Expert => stats.expert_frames += 1,
                Owner::Transit => stats.transit_frames += 1,
                Owner::Free => {}
            }
            stats.live_blocks += f.live_refs as usize;
            stats.reserved_kv_bytes += f.occupied.iter().map(|(lo, hi)| hi - lo).sum::<usize>();
        }
        stats
    }

    pub(crate) fn admit(
        &mut self,
        model: &Checkpoint,
        decoder: &mut Decoder<'_>,
        tokens: usize,
    ) -> Result<bool, String> {
        let layers = decoder.kv_layers()?;
        if layers.len() != self.layers || layers.iter().any(|s| s.kv_stride() != self.stride) {
            return Err("ReFrame decoder geometry changed".into());
        }
        let bytes = block_bytes(self.stride, tokens, self.stats.frame_bytes)?;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or("ReFrame request ids exhausted")?;
        let mut cache = model.elastic_cache()?;
        let Some(blocks) = self.allocate(&mut cache, self.next_id, bytes, self.layers)? else {
            return Ok(false);
        };
        for (layer, block) in layers.into_iter().zip(blocks) {
            layer.bind_kv(block);
        }
        Ok(true)
    }

    fn allocate(
        &mut self,
        cache: &mut ExpertCache,
        id: RequestId,
        bytes: usize,
        demand: usize,
    ) -> Result<Option<Vec<Block>>, String> {
        let eligible = self
            .shared
            .iter()
            .chain(self.expert.values())
            .map(|f| f.borrow().capacity(id, bytes))
            .sum();
        if eligible < demand {
            self.stats.pressure_events += 1;
            let cap = self.stats.loan_cap - self.stats.active_loans;
            let candidates = cache.cold_slabs(cap)?;
            let Some(k) = prefix(
                demand,
                eligible,
                candidates.iter().map(|(_, slab)| slab.bytes / bytes),
            ) else {
                return Ok(None);
            };
            // Reserve generations for both directions before retiring any
            // candidate. A wrap must never strand a partially issued loan.
            for (sid, _) in candidates.iter().take(k) {
                if let Some(frame) = self.expert.get(sid) {
                    let f = frame.borrow();
                    if f.owner != Owner::Expert || f.live_refs != 0 || f.generation > u64::MAX - 2 {
                        return Err("unavailable ReFrame candidate".into());
                    }
                }
            }
            for (sid, slab) in candidates.into_iter().take(k) {
                let frame = self
                    .expert
                    .entry(sid)
                    .or_insert_with(|| Frame::new(slab, Owner::Expert));
                // The slab is already a shared-storage MTLBuffer. No copy or
                // clear is needed: causal attention writes each row before use.
                frame
                    .borrow_mut()
                    .transition(Owner::Expert, Owner::Kv, Some(id), || {
                        cache.retire_slab(sid);
                        Ok(())
                    })?;
                self.stats.borrowed_frames += 1;
                self.stats.active_loans += 1;
                self.stats.peak_loans = self.stats.peak_loans.max(self.stats.active_loans);
            }
        }

        // Eq. 3: take all eligible private slots before touching shared frames.
        let mut blocks = Vec::with_capacity(demand);
        for handle in self.expert.values().chain(&self.shared) {
            let generation = handle.borrow().generation;
            while blocks.len() < demand {
                let Some(block) = Frame::pin(handle, id, generation, bytes) else {
                    break;
                };
                if handle.borrow().lease.is_some() {
                    self.stats.private_blocks_allocated += 1;
                } else {
                    self.stats.shared_blocks_allocated += 1;
                }
                blocks.push(block);
            }
            if blocks.len() == demand {
                break;
            }
        }
        assert_eq!(blocks.len(), demand);
        Ok(Some(blocks))
    }

    pub(crate) fn reap(&mut self, cache: &mut ExpertCache) -> Result<(), String> {
        for (&sid, handle) in &self.expert {
            let mut f = handle.borrow_mut();
            if f.owner != Owner::Kv || f.live_refs != 0 {
                continue;
            }
            f.transition(Owner::Kv, Owner::Expert, None, || {
                self.stats.restored_planes += cache.restore_slab(sid)?;
                Ok(())
            })?;
            self.stats.active_loans -= 1;
            self.stats.returned_frames += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::Linear;

    fn arena(shared: Vec<Handle>, frame_bytes: usize, loan_cap: usize) -> Arena {
        Arena {
            stats: Stats {
                frame_bytes,
                shared_frames: shared.len(),
                loan_cap,
                ..Stats::default()
            },
            stride: 256,
            layers: 1,
            next_id: 0,
            expert: BTreeMap::new(),
            shared,
        }
    }

    #[test]
    fn published_generation_is_exclusive_and_every_pin_prevents_retirement() {
        let gpu = Linear::new().unwrap();
        let f = Frame::new(gpu.alloc_slab(4096).unwrap(), Owner::Expert);
        for id in 1..=128 {
            let previous = f.borrow().generation;
            assert!(Frame::pin(&f, id, previous, 256).is_none());
            f.borrow_mut()
                .transition(Owner::Expert, Owner::Kv, Some(id), || Ok(()))
                .unwrap();
            let generation = f.borrow().generation;
            assert!(generation > previous);
            assert!(Frame::pin(&f, id, generation - 2, 256).is_none());
            assert!(Frame::pin(&f, id + 1, generation, 256).is_none());
            let mut pins: Vec<_> = (0..id % 15 + 1)
                .map(|_| Frame::pin(&f, id, generation, 256).unwrap())
                .collect();
            while !pins.is_empty() {
                assert!(
                    f.borrow_mut()
                        .transition(Owner::Kv, Owner::Expert, None, || panic!())
                        .is_err()
                );
                assert_eq!(f.borrow().owner, Owner::Kv);
                assert_eq!(f.borrow().generation, generation);
                assert_eq!(f.borrow().live_refs as usize, pins.len());
                pins.pop();
            }
            f.borrow_mut()
                .transition(Owner::Kv, Owner::Expert, None, || Ok(()))
                .unwrap();
            assert!(f.borrow().generation > generation);
            assert!(Frame::pin(&f, id, generation, 256).is_none());
        }
        let mut frame = f.borrow_mut();
        let last = frame.generation;
        assert!(
            frame
                .transition(Owner::Expert, Owner::Kv, Some(1), || Err("failed".into()))
                .is_err()
        );
        assert_eq!(
            (frame.owner, frame.generation, frame.lease),
            (Owner::Transit, last, None)
        );
        assert!(!frame.eligible(1, last));
        assert!(
            frame
                .transition(Owner::Transit, Owner::Expert, None, || panic!())
                .is_err()
        );
        let other = Frame::new(gpu.alloc_slab(4096).unwrap(), Owner::Expert);
        let mut other = other.borrow_mut();
        other.generation = u64::MAX;
        assert!(
            other
                .transition(Owner::Expert, Owner::Kv, Some(1), || panic!())
                .is_err()
        );
        assert_eq!(other.owner, Owner::Expert);
    }

    #[test]
    fn exhaustive_minimum_prefix_counts_only_complete_blocks() {
        for a in 0..=5 {
            for b in 0..=5 {
                for cap in 0..=2 {
                    for shared in 0..=6 {
                        for demand in 0..=18 {
                            let candidates = [a, b];
                            let expected =
                                (0..=cap).find(|&k| shared + candidates[..k].iter().sum::<usize>() >= demand);
                            assert_eq!(prefix(demand, shared, candidates.into_iter().take(cap)), expected);
                        }
                    }
                }
            }
        }
        assert!(block_bytes(usize::MAX, 2, 4096).is_err());
        assert!(block_bytes(256, 17, 4096).is_err());
    }

    #[test]
    fn exhaustive_private_first_preserves_shared_capacity_and_excludes_other_leases() {
        let gpu = Linear::new().unwrap();
        let mut cache = ExpertCache::new(Vec::new(), 128 << 20).unwrap();
        let shared = Frame::new(gpu.alloc_slab(2048).unwrap(), Owner::Kv);
        let private = Frame::new(gpu.alloc_slab(2048).unwrap(), Owner::Expert);
        private
            .borrow_mut()
            .transition(Owner::Expert, Owner::Kv, Some(1), || Ok(()))
            .unwrap();
        let mut arena = arena(vec![shared.clone()], 2048, 0);
        arena.expert.insert(0, private.clone());
        for p in 0..=8 {
            let _private: Vec<_> = (p..8).map(|_| Frame::pin(&private, 1, 2, 256).unwrap()).collect();
            for s in 0..=8 {
                let _shared: Vec<_> = (s..8).map(|_| Frame::pin(&shared, 2, 1, 256).unwrap()).collect();
                for demand in 0..=p + s {
                    let allocation = arena.allocate(&mut cache, 1, 256, demand).unwrap().unwrap();
                    let optimum = demand.saturating_sub(p);
                    assert_eq!(shared.borrow().capacity(2, 256), s - optimum);
                    assert_eq!(private.borrow().capacity(2, 256), 0);
                    assert!(
                        allocation
                            .iter()
                            .take(demand - optimum)
                            .all(|b| Rc::ptr_eq(&b.frame, &private))
                    );
                    assert!(
                        arena
                            .allocate(&mut cache, 2, 256, s - optimum + 1)
                            .unwrap()
                            .is_none()
                    );
                    drop(allocation);
                    assert_eq!(shared.borrow().capacity(2, 256), s);
                    assert_eq!(private.borrow().capacity(1, 256), p);
                }
            }
        }
    }

    #[test]
    fn metal_writes_only_the_bound_range_of_the_borrowed_slab() {
        use crate::{
            checkpoint::Matrix,
            linear::{
                ExpertBuffer,
                attention::{Shape, State},
            },
        };
        use safetensors::Dtype;
        let gpu = Linear::new().unwrap();
        let mut cache = ExpertCache::new(Vec::new(), 128 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        cache.enable_elastic().unwrap();
        let (sid, slab) = cache.cold_slabs(1).unwrap().pop().unwrap();
        // Inspect only the empty expert slab, before and after the entire loan.
        let probe = || ExpertBuffer::from_slab(slab.clone(), sid, 0, 768, Default::default());
        probe().bytes_mut().fill(0x55);
        let mut arena = arena(vec![], cache.frame_bytes(), 1);
        let mut blocks = arena.allocate(&mut cache, 1, 256, 2).unwrap().unwrap();
        let mut state = State::new(
            Shape {
                nk: 1,
                heads: 1,
                dk: 1,
                dv: 1,
                conv: 0,
                gate: 1,
                rotary: 0,
                pos: 0,
                eps: 1e-6,
                theta: 10000.,
                offset: 0.,
                rope_delta: 0, temperature: Default::default(),
            },
            vec![1., 1.],
        )
        .unwrap();
        state.bind_kv(blocks.pop().unwrap());
        assert_eq!(state.kv_view().buffer, slab.handle_ptr());
        let one = 1_f32.to_le_bytes();
        let q = [one, 0_f32.to_le_bytes()].concat();
        fn column(data: &[u8]) -> Matrix<'_> {
            Matrix {
                width: 1,
                rows: data.len() / 4,
                dtype: Dtype::F32,
                data,
                affine: None,
                packed: None,
                quant: None,
                native_quant: None,
            }
        }
        let jobs = [column(&q), column(&one), column(&one), column(&one)];
        for pos in 0..32 {
            state.step(&gpu, &jobs, &[1.], pos, 0.).unwrap();
        }
        assert!(state.memory_ptr().is_null());
        assert!(
            state
                .step(&gpu, &jobs, &[1.], 32, 0.)
                .unwrap_err()
                .contains("reserved KV block")
        );
        drop(state);
        drop(blocks);
        arena.reap(&mut cache).unwrap();
        let data = probe();
        assert!(
            data.bytes()[..256]
                .iter()
                .chain(&data.bytes()[512..])
                .all(|&v| v == 0x55)
        );
        for row in data.bytes()[256..512].chunks_exact(8) {
            assert_eq!(row[4..], one);
        }
    }

    #[test]
    fn fragmentation_and_caps_never_publish_partial_loans() {
        let gpu = Linear::new().unwrap();
        let mut cache = ExpertCache::new(Vec::new(), 128 << 20).unwrap();
        cache.preflight_slab(&gpu).unwrap();
        cache.enable_elastic().unwrap();
        let bytes = cache.frame_bytes();
        let shared = Frame::new(gpu.alloc_slab(bytes).unwrap(), Owner::Kv);
        let mut arena = arena(vec![shared.clone()], bytes, 1);
        let mut pins = arena.allocate(&mut cache, 2, bytes / 4, 4).unwrap().unwrap();
        pins.remove(2);
        pins.remove(0);
        assert_eq!(shared.borrow().capacity(1, bytes / 2), 0);
        assert!(arena.allocate(&mut cache, 1, bytes / 2, 3).unwrap().is_none());
        assert_eq!(arena.stats.borrowed_frames, 0);
        assert_eq!(cache.budget(), 2 * bytes);
        let mut blocks = arena.allocate(&mut cache, 1, bytes / 2, 2).unwrap().unwrap();
        assert_eq!(blocks[0].view().offset, 0);
        assert_eq!(blocks[1].view().offset, bytes / 2);
        assert_eq!(cache.budget(), bytes);
        blocks.pop();
        arena.reap(&mut cache).unwrap();
        assert_eq!(arena.stats.active_loans, 1);
        assert!(arena.allocate(&mut cache, 2, bytes / 2, 1).unwrap().is_none());
        drop(blocks);
        arena.reap(&mut cache).unwrap();
        assert_eq!(cache.budget(), bytes * 2);
        assert_eq!(arena.stats.returned_frames, 1);
    }
}
