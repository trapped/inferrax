//! Fixed projection → attention → projection submission. Matrix storage stays
//! borrowed from the checkpoint. Only this sequence owns the private Metal state.
use super::{Linear, NativeProjection, all_finite, c_char, c_void, metal_error, ptr};
use crate::checkpoint::{Checkpoint, Matrix};
mod prefix;
pub(crate) use prefix::LogPool;
use prefix::{DeltaLog, Recording};
use std::borrow::Cow;
use std::rc::Rc;

// Flattened (request, position) rows, not independent sequences. Keep the
// native status bits, route buffers and Rust pointer tables in agreement.
pub(crate) const MAX_SINGLE_SPAN: usize = 16;
pub(crate) const MAX_ROUTED_ROWS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    pub nk: u32,
    pub heads: u32,
    pub dk: u32,
    pub dv: u32,
    pub conv: u32, // zero denotes gated grouped-query attention
    pub gate: u32, // delta: 0 = SiLU, 1 = sigmoid
    pub rotary: u32,
    pub pos: u32,
    pub eps: f32,
    pub theta: f32,
    pub offset: f32,
    pub rope_delta: i32,
    pub temperature: crate::temperature::NativeTemperature,
}

#[derive(Clone, Copy)]
pub(crate) struct MropeChunk<'a> {
    pub pos: &'a [u32],
    pub qsa_blk_pos: Option<&'a [u32]>,
    pub axis_bits: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct QsaShape {
    pub n_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub block_topk: u32, // zero disables sparse QSA
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TreeMeta {
    pub enabled: u32,
    pub count: u32,
    pub n_branches: u32,
    pub pad: u32,
    pub parent: [i8; 16],
    pub depth: [u8; 16],
    pub anc_mask: [u16; 16],
    pub branch_len: [u8; 16],
    pub branch_fork: [u8; 16],
    pub branch_nodes: [[u8; 16]; 16],
}

impl TreeMeta {
    pub(crate) fn from_parents(parents: &[i8]) -> Result<Self, String> {
        let n = parents.len();
        if !(2..=MAX_SINGLE_SPAN).contains(&n) || parents[0] != -1 {
            return Err("invalid speculative tree topology".into());
        }
        let mut meta = Self {
            enabled: 1,
            count: n as u32,
            n_branches: 0,
            pad: 0,
            parent: [-1; 16],
            depth: [0; 16],
            anc_mask: [0; 16],
            branch_len: [0; 16],
            branch_fork: [0; 16],
            branch_nodes: [[0; 16]; 16],
        };
        let mut has_child = [false; 16];
        meta.anc_mask[0] = 1;
        for i in 1..n {
            let p = parents[i];
            if p < 0 || (p as usize) >= i {
                return Err("speculative tree must be in topological order".into());
            }
            let pu = p as usize;
            meta.parent[i] = p;
            meta.depth[i] = meta.depth[pu] + 1;
            meta.anc_mask[i] = meta.anc_mask[pu] | (1u16 << i);
            has_child[pu] = true;
        }
        let mut leaves: Vec<usize> = (0..n).filter(|&i| !has_child[i]).collect();
        leaves.sort_by(|&a, &b| meta.depth[b].cmp(&meta.depth[a]).then_with(|| a.cmp(&b)));
        let mut visited = [false; 16];
        for (bi, leaf) in leaves.into_iter().enumerate() {
            let mut path = [0u8; 16];
            let mut len = 0usize;
            let mut cur = leaf as i32;
            while cur >= 0 {
                path[len] = cur as u8;
                len += 1;
                cur = meta.parent[cur as usize] as i32;
            }
            path[..len].reverse();
            let mut fork = len;
            for d in 0..len {
                if !visited[path[d] as usize] {
                    fork = d;
                    break;
                }
            }
            for &node in &path[..len] {
                visited[node as usize] = true;
            }
            meta.branch_len[bi] = len as u8;
            meta.branch_fork[bi] = fork as u8;
            meta.branch_nodes[bi][..len].copy_from_slice(&path[..len]);
            meta.n_branches = (bi + 1) as u32;
        }
        debug_assert!(visited[..n].iter().all(|&v| v));
        Ok(meta)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PleCompactItem {
    pub ring: *mut c_void,
    pub width: u32,
    pub kernel: u32,
    pub dilation: u32,
    pub ring_cap: u32,
    pub eps: f32,
}

pub(crate) struct State {
    shape: Shape,
    qsa: QsaShape,
    weights: Rc<Vec<f32>>,
    weights_buf: Option<Rc<super::Packed>>,
    pool: *mut c_void,
    memory: *mut c_void,
    kv: Option<crate::reframe::Block>,
    backup: *mut c_void,
    qsa_raw_k: *mut c_void,
    qsa_block_k: *mut c_void,
    qk_slot: u32,
    backup_qk_slot: u32,
    recording: Option<Recording>,
    // The next Delta update reads the preserved prefix, writing only to memory.
    from_backup: bool,
    poisoned: bool,
    max_pos: usize,
}

/// A Qwen4 span stops at the first missing expert or the end of the group.
pub(crate) struct RoutedInput {
    pub complete: bool,
    pub failure: Option<&'static str>,
    pub residual: Vec<f32>,
    pub x: Vec<f32>,
    pub inject: [f32; 4],
    pub logits: Vec<f32>,
    pub shared: f32,
    /// Metal already selected these experts on a cache miss. In that case
    /// shared and inject also hold the final scales instead of raw logits.
    pub selection: Option<Vec<(usize, f32)>>,
}

pub(crate) struct ResidentExperts<'a> {
    pub addrs: Cow<'a, [[u64; 3]]>, // gate/up/down GPU addresses; shared expert last
    pub table_buf: Option<Rc<super::Packed>>,
    #[expect(clippy::type_complexity)]
    pub slot_map: Option<(u64, [u64; 3], Rc<[[u32; 3]; 256]>)>,
    pub resources: Cow<'a, [*mut c_void]>,
    pub hidden: usize,
    pub k: usize,
    pub normalize: bool,
    pub flags: u32,
    pub selected_start: usize,
    pub selected_end: usize,
}

impl ResidentExperts<'_> {
    pub(crate) fn has_selected(&self) -> bool {
        self.selected_end > self.selected_start
    }
}

#[repr(C)]
struct CachedExperts {
    shape: [u32; 6],
    addrs: *const u64,
    table_buf: *mut c_void,
    resources: *const *mut c_void,
    resource_count: usize,
    ids: *mut u32,
    scores: *mut f32,
    selected: bool,
    completed: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RoutedRow {
    residual: *mut f32,
    inject: *mut f32,
    logits: *mut f32,
    shared: *mut f32,
    failure: u32,
}

#[repr(C)]
struct RouteChain {
    jobs: *const NativeProjection,
    norm: [*const f32; 2],
    norm_buf: [*mut c_void; 2],
    rows: *mut RoutedRow,
    eps: f32,
}

pub(crate) struct PleState {
    ring: *mut c_void,
    pool: *mut c_void,
}

impl PleState {
    pub(crate) fn new() -> Self { Self { ring: ptr::null_mut(), pool: ptr::null_mut() } }
    pub(crate) fn ring_ptr(&self) -> *mut c_void { self.ring }
    pub(crate) fn ring_ptr_mut(&mut self) -> *mut *mut c_void { &mut self.ring }
    fn ptr_mut(&mut self) -> *mut *mut c_void { &mut self.ring }
    pub(crate) fn bind_pool_pub(&mut self, gpu: &Linear) { self.bind_pool(gpu); }
    pub(crate) fn adopt_cloned_ring(&mut self, gpu: &Linear, ring: *mut c_void) {
        self.bind_pool(gpu);
        if !self.ring.is_null() {
            // SAFETY: replacing any prior owned ring buffer on this fresh state.
            unsafe { emlx_pool_recycle(self.pool, self.ring) };
        }
        self.ring = ring;
    }
    fn bind_pool(&mut self, gpu: &Linear) {
        if self.pool.is_null() {
            // SAFETY: gpu handle is live; pool is independently ref-counted.
            self.pool = unsafe { emlx_pool_retain(gpu.handle.as_ptr()) };
        }
    }
}

impl Drop for PleState {
    fn drop(&mut self) {
        // SAFETY: unique owner of the retained private PLE ring buffer and pool ref.
        unsafe {
            if !self.ring.is_null() { emlx_pool_recycle(self.pool, self.ring); }
            if !self.pool.is_null() { emlx_pool_release(self.pool); }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CachedPleBindings {
    pub(crate) key_proj: NativeProjection,
    pub(crate) value_proj: NativeProjection,
    pub(crate) norm_key_buf: *mut c_void,
    pub(crate) norm_query_buf: *mut c_void,
    pub(crate) norm_conv_buf: *mut c_void,
    pub(crate) conv_w_buf: *mut c_void,
}

pub(crate) enum PleBinding<'a> {
    Cached(CachedPleBindings),
    Dynamic {
        key_proj: Matrix<'a>,
        value_proj: Matrix<'a>,
        norm_key_buf: &'a super::Packed,
        norm_query_buf: &'a super::Packed,
        norm_conv_buf: &'a super::Packed,
        conv_w_buf: &'a super::Packed,
    },
}

pub(crate) struct PleRoute<'a> {
    pub states: Vec<&'a mut PleState>,
    pub pos: Vec<u32>,
    pub binding: PleBinding<'a>,
    pub embeds: Vec<f32>,
    pub embed_dim: usize,
    pub kernel: usize,
    pub dilation: usize,
    pub ring_cap: usize,
}

#[repr(C)]
struct PleLayer {
    states: [*mut *mut c_void; 64],
    pos: [u32; 64],
    key_proj: *const NativeProjection,
    value_proj: *const NativeProjection,
    embeds: *const f32,
    norm_key_buf: *mut c_void,
    norm_query_buf: *mut c_void,
    norm_conv_buf: *mut c_void,
    conv_w_buf: *mut c_void,
    embed_dim: u32,
    kernel: u32,
    dilation: u32,
    ring_cap: u32,
    eps: f32,
}

/// Reusable host-side scratch buffers owned by `Linear` so warm routed forward
/// passes avoid per-token heap allocations and zero-filling across any model.
#[derive(Default)]
pub(crate) struct RoutedScratch {
    residual: Vec<f32>,
    inject: Vec<f32>,
    logits: Vec<f32>,
    shared: Vec<f32>,
    outputs: Vec<f32>,
    ids: Vec<u32>,
    scores: Vec<f32>,
    selected: Vec<u32>,
    tail_hidden: Vec<f32>,
    tail_pre_mixer: Vec<f32>,
    error_buf: Vec<u8>,
    work: Vec<RouteWork>,
    descriptors: Vec<AttentionLayer>,
}

impl RoutedScratch {
    pub(crate) fn selected_buf(&self) -> &[u32] {
        &self.selected
    }
}

/// Sequence states per layer for a routed forward pass (up to 64 concurrent sequences).
pub(crate) struct SmallStates<'a> {
    items: Vec<&'a mut State>,
}

impl<'a> SmallStates<'a> {
    pub(crate) fn single(state: &'a mut State) -> Self {
        Self { items: vec![state] }
    }
    pub(crate) fn len(&self) -> usize { self.items.len() }
    pub(crate) fn push(&mut self, state: &'a mut State) {
        assert!(self.items.len() < MAX_ROUTED_ROWS, "routed sequence limit exceeded");
        self.items.push(state);
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &State> {
        self.items.iter().map(|s| &**s)
    }
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut State> {
        self.items.iter_mut().map(|s| &mut **s)
    }
    pub(crate) fn split_first_mut(&mut self) -> Option<(&mut State, impl Iterator<Item = &mut State>)> {
        let (first, rest) = self.items.split_first_mut()?;
        Some((&mut **first, rest.iter_mut().map(|s| &mut **s)))
    }
}

/// Pre-validated static Metal projection descriptors for one routed transformer layer,
/// cached once all shared weights and norms reside in persistent Metal buffers.
#[derive(Clone, Copy)]
pub(crate) struct CachedRouteBindings {
    pub(crate) attention: [NativeProjection; 5],
    pub(crate) mixers: [NativeProjection; 8],
    pub(crate) norm_bufs: [*mut c_void; 2],
    pub(crate) width: usize,
    pub(crate) channels: usize,
    pub(crate) experts: usize,
    pub(crate) selector: Option<(usize, bool)>,
}

#[expect(clippy::large_enum_variant)]
pub(crate) enum RouteBinding<'a> {
    Cached(Rc<CachedRouteBindings>),
    Dynamic {
        attention: [Option<Matrix<'a>>; 5],
        attention_len: usize,
        mixers: [Matrix<'a>; 8],
        norms: [std::borrow::Cow<'a, [f32]>; 2],
        norm_bufs: [Option<&'a super::Packed>; 2],
        selector: Option<(usize, bool)>,
    },
}

impl RouteBinding<'_> {
    fn experts(&self) -> usize {
        match self {
            Self::Cached(b) => b.experts,
            Self::Dynamic { mixers, .. } => mixers[6].rows,
        }
    }

    fn selector(&self) -> Option<(usize, bool)> {
        match self {
            Self::Cached(b) => b.selector,
            Self::Dynamic { selector, .. } => *selector,
        }
    }
}

pub(crate) fn build_cached_bindings(
    state: &State,
    attention: &[Option<Matrix<'_>>],
    mixers: &[Matrix<'_>; 8],
    norms: &[std::borrow::Cow<'_, [f32]>; 2],
    norm_bufs: [Option<&super::Packed>; 2],
    selector: Option<(usize, bool)>,
) -> Result<Option<CachedRouteBindings>, String> {
    let [Some(ba), Some(bb)] = norm_bufs else { return Ok(None); };
    if mixers.iter().any(|m| m.packed.is_none()) || attention.iter().any(|m| m.as_ref().is_none_or(|m| m.packed.is_none())) {
        return Ok(None);
    }
    let width = mixers[6].width;
    let channels = width * 4;
    let experts = mixers[6].rows;
    if channels == 0 || experts > 4096 || norms.iter().any(|w| w.len() != channels)
        || (mixers[6].width, mixers[7].width, mixers[7].rows) != (width, width, 1) {
        return Ok(None);
    }
    for trio in mixers[..6].chunks_exact(3) {
        if (trio[0].width, trio[0].rows) != (channels, 4) || trio[1].width != channels
            || (trio[2].width, trio[2].rows) != (trio[1].rows, channels) {
            return Ok(None);
        }
    }
    let s = &state.shape;
    let qsa = state.qsa;
    let k = (s.nk * s.dk) as usize;
    let v = (s.heads * s.dv) as usize;
    let heads = s.heads as usize;
    let has_qsa = s.conv == 0 && qsa.block_topk > 0;
    let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
    let want_len = expected.len() + 1 + usize::from(has_qsa);
    if attention.len() != want_len { return Ok(None); }
    let mut attn_native = [NativeProjection::zeroed(); 5];
    for (i, m) in attention.iter().enumerate() {
        let m = m.as_ref().unwrap();
        let (rows, cols) = if has_qsa && i == 4 {
            (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
        } else {
            match expected.get(i) {
                Some(&rows) => (rows, width),
                None => (width, v),
            }
        };
        if (m.rows, m.width) != (rows, cols) { return Ok(None); }
        attn_native[i] = NativeProjection::matrix(m)?;
    }
    let mut mixer_native = [NativeProjection::zeroed(); 8];
    for (dst, m) in mixer_native.iter_mut().zip(mixers.iter()) {
        *dst = NativeProjection::matrix(m)?;
    }
    for i in [1, 4] { mixer_native[i].layout.silu_scale = 0.25; }
    Ok(Some(CachedRouteBindings {
        attention: attn_native,
        mixers: mixer_native,
        norm_bufs: [ba.handle.as_ptr(), bb.handle.as_ptr()],
        width,
        channels,
        experts,
        selector,
    }))
}

pub(crate) struct Route<'a> {
    pub states: SmallStates<'a>,
    pub binding: RouteBinding<'a>,
    pub cache: Option<(&'a [String; 3], ResidentExperts<'a>)>,
    pub capture: Option<Vec<f32>>,
    pub ple: Option<PleRoute<'a>>,
}

// Own every pointer target through the synchronous FFI call. Cached layers
// borrow directly from `Rc<CachedRouteBindings>` without copying 13 projections.
struct RouteWork {
    attention_ptr: *const NativeProjection,
    mixers_ptr: *const NativeProjection,
    _dynamic: Option<Box<([NativeProjection; 5], [NativeProjection; 8])>>,
    cache: Option<CachedExperts>,
    chain: RouteChain,
    ple_key: Option<NativeProjection>,
    ple_value: Option<NativeProjection>,
    ple: Option<PleLayer>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct KvView {
    pub buffer: *mut c_void,
    pub offset: usize,
    pub bytes: usize,
}

unsafe extern "C" {
    fn emlx_kv_token_bytes(shape: Shape) -> usize;
}

#[repr(C)]
struct AttentionLayer {
    states: [*mut *mut c_void; 64],
    kv: [KvView; 64],
    sources: [*mut c_void; 64],
    logs: [DeltaLog; 64],
    qk_slots: [u32; 64],
    seq_pos: [u32; 64],
    sequences: usize,
    shape: Shape,
    jobs: *const NativeProjection,
    weights: *const f32,
    weights_buf: *mut c_void,
    weight_count: usize,
    chain: *const RouteChain,
    cache: *mut CachedExperts,
    capture: *mut f32,
    ple: *const PleLayer,
    qsa: QsaShape,
    qsa_raw_states: [*mut *mut c_void; 64],
    qsa_block_states: [*mut *mut c_void; 64],
    mrope_pos: *const u32,
    qsa_blk_mrope_pos: *const u32,
    mrope_axis_lo: u64,
    mrope_axis_hi: u64,
}

#[repr(C)]
struct FinalTail {
    down: *const NativeProjection,
    up: *const NativeProjection,
    norm: *const f32,
    norm_buf: *mut c_void,
    lm_head: *const NativeProjection,
    tokens: *mut u32,
    hidden: *mut f32,
    pre_mixer: *mut f32,
    eps: f32,
    head_last_only: bool,
    need_hidden: bool,
    completed: bool,
    head_completed: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct CachedFinalBindings {
    pub(crate) down: NativeProjection,
    pub(crate) up: NativeProjection,
    pub(crate) norm_buf: *mut c_void,
    pub(crate) lm_head: Option<NativeProjection>,
    pub(crate) channels: usize,
    pub(crate) width: usize,
}

pub(crate) enum FinalSpec<'a> {
    Cached {
        bindings: CachedFinalBindings,
        head_last_only: bool,
        need_hidden: bool,
        need_pre_mixer: bool,
    },
    Dynamic {
        down: Matrix<'a>,
        up: Matrix<'a>,
        norm: std::borrow::Cow<'a, [f32]>,
        norm_buf: Option<&'a super::Packed>,
        lm_head: Option<Matrix<'a>>,
        head_last_only: bool,
        need_hidden: bool,
        need_pre_mixer: bool,
    },
}

pub(crate) struct FinalOut {
    pub hidden: Vec<Vec<f32>>,
    pub tokens: Option<Vec<u32>>,
    pub pre_mixer: Vec<Vec<f32>>,
}

unsafe extern "C" {
    fn emlx_attention_apply_tree(
        handle: *mut c_void, layers: *const AttentionLayer, depth: usize,
        inputs: *const *const f32, outputs: *const *mut f32, count: usize,
        slabs: *const *mut c_void, slab_count: usize,
        tail: *mut FinalTail, tree: *const TreeMeta,
        advanced: *mut usize, error: *mut c_char, capacity: usize,
    ) -> bool;
    fn emlx_attention_apply(
        handle: *mut c_void, layers: *const AttentionLayer, depth: usize,
        inputs: *const *const f32, outputs: *const *mut f32, count: usize,
        slabs: *const *mut c_void, slab_count: usize,
        tail: *mut FinalTail, advanced: *mut usize, error: *mut c_char, capacity: usize,
    ) -> bool;
    fn emlx_final_mixer(
        handle: *mut c_void, tail: *mut FinalTail, inputs: *const *const f32,
        count: usize, error: *mut c_char, capacity: usize,
    ) -> bool;
    fn emlx_attention_spare(handle: *mut c_void, memory: *mut c_void) -> *mut c_void;
    fn emlx_attention_destroy(memory: *mut c_void);
    fn emlx_pool_retain(handle: *mut c_void) -> *mut c_void;
    fn emlx_pool_recycle(pool: *mut c_void, memory: *mut c_void);
    fn emlx_pool_release(pool: *mut c_void);
}

pub(crate) fn final_mixer(gpu: &Linear, spec: &FinalSpec<'_>, streams: &[&[f32]], eps: f32)
    -> Result<Option<Vec<Vec<f32>>>, String>
{
    let FinalSpec::Dynamic { down: spec_down, up: spec_up, norm: spec_norm, norm_buf: spec_norm_buf, .. } = spec else {
        return Ok(None);
    };
    if streams.is_empty() || streams.len() > MAX_ROUTED_ROWS || !eps.is_finite() || eps <= 0. {
        return Ok(None);
    }
    let channels = streams[0].len();
    if channels == 0 || !channels.is_multiple_of(4) || streams.iter().any(|x| x.len() != channels || !all_finite(x)) {
        return Ok(None);
    }
    if spec_down.packed.is_none() || spec_up.packed.is_none() || spec_norm.len() != channels
        || spec_down.width != channels || spec_up.rows != channels || spec_up.width != spec_down.rows
    {
        return Ok(None);
    }
    let width = channels / 4;
    let down = NativeProjection::matrix(spec_down)?;
    let up = NativeProjection::matrix(spec_up)?;
    let mut hidden = vec![0.0f32; streams.len() * width];
    let mut tail = FinalTail {
        down: &down,
        up: &up,
        norm: spec_norm.as_ptr(),
        norm_buf: spec_norm_buf.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
        lm_head: ptr::null(),
        tokens: ptr::null_mut(),
        hidden: hidden.as_mut_ptr(),
        pre_mixer: ptr::null_mut(),
        eps,
        head_last_only: false,
        need_hidden: true,
        completed: false,
        head_completed: false,
    };
    let mut inputs = [ptr::null(); MAX_ROUTED_ROWS];
    for (i, x) in streams.iter().enumerate() { inputs[i] = x.as_ptr(); }
    let mut error = [0_u8; 4096];
    // SAFETY: down, up, norm, norm_buf, inputs and hidden stay live until completion.
    let ok = unsafe {
        emlx_final_mixer(gpu.handle.as_ptr(), &mut tail, inputs.as_ptr(), streams.len(),
            error.as_mut_ptr().cast(), error.len())
    };
    if !ok { return Err(metal_error(&error)); }
    if !tail.completed || !all_finite(&hidden) { return Ok(None); }
    Ok(Some(hidden.chunks_exact(width).map(|c| c.to_vec()).collect()))
}

impl State {
    #[cfg(test)]
    pub(crate) fn new(shape: Shape, weights: Vec<f32>) -> Result<Self, String> {
        Self::new_with_qsa(shape, QsaShape::default(), weights)
    }

    pub(crate) fn new_with_qsa(shape: Shape, qsa: QsaShape, weights: Vec<f32>) -> Result<Self, String> {
        let s = shape;
        if !(1..=64).contains(&s.heads) || s.nk == 0 || !s.heads.is_multiple_of(s.nk)
            || !(1..=256).contains(&s.dk) || !(1..=256).contains(&s.dv)
            || s.conv > 8 || (if s.conv == 0 { s.gate > 7 || (s.gate >= 4 && !s.dk.is_multiple_of(32)) } else { s.gate > 1 }) || s.rotary > s.dk || !s.rotary.is_multiple_of(2)
            || (s.conv == 0 && s.dk != s.dv) || s.pos != 0
            || !s.eps.is_finite() || s.eps <= 0. || !s.theta.is_finite() || s.theta <= 0.
        {
            return Err("invalid resident attention shape".into());
        }
        if qsa.block_topk > 0
            && (s.conv != 0 || qsa.n_heads == 0 || qsa.n_heads > 16
                || qsa.head_dim == 0 || qsa.head_dim > 256 || qsa.compress_ratio == 0
                || qsa.block_topk > 2048 || s.rotary > qsa.head_dim)
            {
                return Err("invalid resident QSA shape".into());
            }
        let qsa_norms = if s.conv == 0 && qsa.block_topk > 0 { 2 * qsa.head_dim } else { 0 };
        let expected = if s.conv == 0 { 2 * s.dk + qsa_norms } else {
            (2 * s.nk * s.dk + s.heads * s.dv) * s.conv + 2 * s.heads + s.dv
        };
        if weights.len() != expected as usize || !all_finite(&weights) {
            return Err("invalid resident attention weights".into());
        }
        Ok(Self {
            shape, qsa, weights: Rc::new(weights), weights_buf: None, pool: ptr::null_mut(),
            memory: ptr::null_mut(), kv: None, backup: ptr::null_mut(),
            qsa_raw_k: ptr::null_mut(), qsa_block_k: ptr::null_mut(),
            qk_slot: 0, backup_qk_slot: 0, recording: None, from_backup: false, poisoned: false, max_pos: 2048,
        })
    }

    pub(crate) fn weights_rc(&self) -> Rc<Vec<f32>> {
        self.weights.clone()
    }

    pub(crate) fn from_validated(shape: Shape, qsa: QsaShape, weights: Rc<Vec<f32>>, weights_buf: Option<Rc<super::Packed>>) -> Self {
        Self {
            shape, qsa, weights, weights_buf, pool: ptr::null_mut(),
            memory: ptr::null_mut(), kv: None, backup: ptr::null_mut(),
            qsa_raw_k: ptr::null_mut(), qsa_block_k: ptr::null_mut(),
            qk_slot: 0, backup_qk_slot: 0, recording: None, from_backup: false, poisoned: false, max_pos: 2048,
        }
    }

    pub(crate) fn set_max_pos(&mut self, max_pos: usize) {
        self.max_pos = max_pos.clamp(1, (u32::MAX as usize) / 2);
    }

    pub(crate) fn set_rope_delta(&mut self, delta: i32) {
        if self.shape.conv == 0 {
            self.shape.rope_delta = delta;
        }
    }

    pub(crate) fn kv_stride(&self) -> usize {
        // SAFETY: the same validated repr(C) shape is passed to the kernels.
        unsafe { emlx_kv_token_bytes(self.shape) }
    }

    pub(crate) fn bind_kv(&mut self, block: crate::reframe::Block) {
        assert!(self.memory.is_null() && self.kv.is_none() && self.shape.conv == 0);
        self.kv = Some(block);
    }

    pub(crate) fn has_bound_kv(&self) -> bool { self.kv.is_some() }

    pub(crate) fn kv_view(&self) -> KvView {
        self.kv.as_ref().map_or_else(KvView::default, |b| b.view())
    }

    pub(crate) fn shape_val(&self) -> Shape { self.shape }
    pub(crate) fn qsa_val(&self) -> QsaShape { self.qsa }
    pub(crate) fn qsa_ptrs_mut(&mut self) -> (*mut *mut c_void, *mut *mut c_void) {
        (&mut self.qsa_raw_k, &mut self.qsa_block_k)
    }
    pub(crate) fn is_clean_for_prefill(&self, pos: usize, span: usize) -> bool {
        !self.poisoned
            && !self.from_backup
            && self.recording.is_none()
            && pos == self.shape.pos as usize
            && pos + span <= self.max_pos
    }
    pub(crate) fn memory_ptr(&self) -> *mut c_void { self.memory }
    pub(crate) fn memory_ptr_mut(&mut self) -> *mut *mut c_void { &mut self.memory }
    pub(crate) fn qsa_raw_k_ptr(&self) -> *mut c_void { self.qsa_raw_k }
    pub(crate) fn qsa_block_k_ptr(&self) -> *mut c_void { self.qsa_block_k }
    pub(crate) fn qk_slot(&self) -> u32 { self.qk_slot }
    pub(crate) fn qk_slot_ptr_mut(&mut self) -> *mut u32 { &mut self.qk_slot }
    pub(crate) fn adopt_cloned_state(
        &mut self,
        gpu: &Linear,
        src: &State,
        memory: *mut c_void,
        qsa_raw_k: *mut c_void,
        qsa_block_k: *mut c_void,
    ) {
        self.bind_pool(gpu);
        if !self.memory.is_null() {
            unsafe { emlx_pool_recycle(self.pool, self.memory) };
        }
        if !self.qsa_raw_k.is_null() {
            unsafe { emlx_pool_recycle(self.pool, self.qsa_raw_k) };
        }
        if !self.qsa_block_k.is_null() {
            unsafe { emlx_pool_recycle(self.pool, self.qsa_block_k) };
        }
        self.memory = memory;
        self.qsa_raw_k = qsa_raw_k;
        self.qsa_block_k = qsa_block_k;
        self.shape = src.shape;
        self.qsa = src.qsa;
        self.qk_slot = src.qk_slot;
        self.backup_qk_slot = src.qk_slot;
        self.from_backup = false;
        self.recording = None;
        self.poisoned = false;
        self.max_pos = src.max_pos;
    }
    pub(crate) fn restore_prompt_meta(&mut self, pos: usize, qk_slot: u32) {
        self.shape.pos = pos as u32;
        self.qk_slot = qk_slot;
        self.backup_qk_slot = qk_slot;
        self.from_backup = false;
        self.recording = None;
    }
    pub(crate) fn weights_slice(&self) -> &[f32] { &self.weights }
    pub(crate) fn weights_buf_ptr(&self) -> *mut c_void {
        self.weights_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr())
    }
    pub(crate) fn bind_pool_pub(&mut self, gpu: &Linear) { self.bind_pool(gpu); }
    pub(crate) fn advance_pos(&mut self, count: usize) {
        self.shape.pos = self.shape.pos.checked_add(count as u32).expect("prefill position overflow");
    }
    pub(crate) fn poison(&mut self) { self.poisoned = true; }

    fn bind_pool(&mut self, gpu: &Linear) {
        if self.pool.is_null() {
            // SAFETY: gpu handle is live; pool is independently ref-counted.
            self.pool = unsafe { emlx_pool_retain(gpu.handle.as_ptr()) };
        }
    }

    // Reserve all destinations before switching any layer. No blit: Delta
    // reads each tap and matrix entry before replacing it, even for one token.
    pub(crate) fn save<'a>(gpu: &Linear, layers: impl Iterator<Item = &'a mut Self>, pos: usize) -> Result<bool, String> {
        let mut layers: Vec<_> = layers.collect();
        if layers.iter().any(|s| s.poisoned || s.from_backup || s.recording.is_some() || pos != s.shape.pos as usize) {
            return Err("invalid attention snapshot position".into());
        }
        if pos == 0 { return Ok(true); }
        layers.retain(|s| s.shape.conv != 0);
        for state in &mut layers {
            state.bind_pool(gpu);
            if state.backup.is_null() {
                // SAFETY: memory owns the live layer's private buffer. The
                // returned spare is a distinct retained allocation or null.
                state.backup = unsafe { emlx_attention_spare(gpu.handle.as_ptr(), state.memory) };
                if state.backup.is_null() {
                    for layer in layers {
                        // SAFETY: backup slots are idle until all are reserved.
                        unsafe { emlx_pool_recycle(layer.pool, layer.backup) };
                        layer.backup = ptr::null_mut();
                    }
                    return Ok(false);
                }
            }
        }
        for state in layers {
            std::mem::swap(&mut state.memory, &mut state.backup);
            std::mem::swap(&mut state.qk_slot, &mut state.backup_qk_slot);
            state.from_backup = true;
        }
        Ok(true)
    }

    pub(crate) fn restore(&mut self, pos: usize) {
        self.recording = None;
        if self.shape.conv != 0 {
            std::mem::swap(&mut self.memory, &mut self.backup);
            std::mem::swap(&mut self.qk_slot, &mut self.backup_qk_slot);
            if pos == 0 {
                self.qk_slot = 0;
                if !self.memory.is_null() {
                    // A previous rejected first window may have left spare storage.
                    // A null live handle requests a fresh zero-initialized state.
                    // SAFETY: the owned spare is not referenced by any command.
                    unsafe { emlx_attention_destroy(self.memory) };
                    self.memory = ptr::null_mut();
                }
            }
        }
        self.shape.pos = pos as u32;
        self.from_backup = false;
        self.poisoned = false;
    }

    pub(crate) fn step(&mut self, gpu: &Linear, matrices: &[Matrix<'_>], x: &[f32], pos: usize, offset: f32)
        -> Result<Vec<f32>, String>
    {
        self.steps(gpu, matrices, &[x], pos, offset)?.pop().ok_or("missing attention output".into())
    }

    pub(crate) fn steps(&mut self, gpu: &Linear, matrices: &[Matrix<'_>], xs: &[&[f32]], pos: usize, offset: f32)
        -> Result<Vec<Vec<f32>>, String>
    {
        self.steps_with_kv(gpu, matrices, xs, pos, offset, None)
    }

    pub(crate) fn steps_with_kv(&mut self, gpu: &Linear, matrices: &[Matrix<'_>], xs: &[&[f32]], pos: usize,
        offset: f32, stage: Option<KvView>) -> Result<Vec<Vec<f32>>, String>
    {
        let width = xs.first().ok_or("empty attention input")?.len();
        let jobs = self.projections(matrices, xs.len(), width, pos, offset)?;
        if let Some(i) = xs.iter().position(|x| x.len() != width || !all_finite(x)) {
            return Err(format!("invalid resident attention input at position {}", pos + i));
        }
        let mut layer = self.descriptor(gpu, &jobs, offset);
        if let Some(view) = stage {
            layer.kv[0] = view;
            layer.shape.gate = 2; // DemandKV master is FP16
            layer.qsa = QsaShape::default(); // dense prefill
        }
        // SAFETY: the checked jobs, weights and exclusive state outlive this call.
        let (advanced, output) = unsafe { submit(gpu, &[layer], xs, width, &[], ptr::null_mut()) }
            .inspect_err(|_| self.poisoned = true)?;
        if advanced == 0 { return Err("attention staging capacity exceeded".into()); }
        self.shape.pos += xs.len() as u32;
        if self.shape.conv > 1 {
            self.qk_slot = if self.from_backup { 0 } else { self.qk_slot ^ 1 };
        }
        self.from_backup = false;
        Ok(output)
    }

    pub(crate) fn ensure_weights_buf(&mut self, c: &Checkpoint, key: &str) -> Result<(), String> {
        if self.weights_buf.is_none() && !self.weights.is_empty() {
            if let Some(buf) = c.cached_aux_f32_buffer(key, &self.weights)? {
                self.weights_buf = Some(buf);
            }
        }
        Ok(())
    }

    fn descriptor(&mut self, gpu: &Linear, jobs: &[NativeProjection], offset: f32) -> AttentionLayer {
        self.descriptor_ptr(gpu, jobs.as_ptr(), offset)
    }

    fn descriptor_ptr(&mut self, gpu: &Linear, jobs: *const NativeProjection, offset: f32) -> AttentionLayer {
        self.bind_pool(gpu);
        if self.weights_buf.is_none() && !self.weights.is_empty() {
            let bytes = std::mem::size_of_val(self.weights.as_slice());
            // SAFETY: self.weights is a valid contiguous f32 slice.
            let raw = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().cast::<u8>(), bytes) };
            self.weights_buf = gpu.pack(self.weights.len(), raw, None, bytes + 256).map(Rc::new);
        }
        let logs = [self.log(); 64];
        let mut states = [ptr::null_mut(); 64];
        let mut qsa_raw_states = [ptr::null_mut(); 64];
        let mut qsa_block_states = [ptr::null_mut(); 64];
        let mut sources = [ptr::null_mut(); 64];
        let mut qk_slots = [0u32; 64];
        let mut seq_pos = [0u32; 64];
        seq_pos[0] = self.shape.pos;
        if self.from_backup {
            sources[0] = self.backup;
            qk_slots[0] = self.backup_qk_slot;
        } else {
            qk_slots[0] = self.qk_slot;
        }
        states[0] = &mut self.memory;
        qsa_raw_states[0] = &mut self.qsa_raw_k;
        qsa_block_states[0] = &mut self.qsa_block_k;
        let mut kv = [KvView::default(); 64];
        kv[0] = self.kv_view();
        AttentionLayer {
            states, kv, sources, logs, qk_slots, seq_pos, sequences: 1, shape: Shape { offset, ..self.shape }, jobs,
            weights: self.weights.as_ptr(),
            weights_buf: self.weights_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
            weight_count: self.weights.len(),
            chain: ptr::null(), cache: ptr::null_mut(), capture: ptr::null_mut(), ple: ptr::null(),
            qsa: self.qsa, qsa_raw_states, qsa_block_states,
            mrope_pos: ptr::null(),
            qsa_blk_mrope_pos: ptr::null(),
            mrope_axis_lo: 0,
            mrope_axis_hi: 0,
        }
    }

    pub(crate) const MAX_DEPTH: usize = 48;

    /// Bind consecutive layers. Only the prefix through the first
    /// miss advances. Its final post-attention residual is the host fallback.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn routed(gpu: &Linear, layers: &mut [Route<'_>], streams: &[&[f32]], positions: &[usize], eps: f32,
                         slabs: &[*mut c_void], final_spec: Option<FinalSpec<'_>>,
                         mrope: Option<MropeChunk<'_>>)
        -> Result<(usize, Vec<RoutedInput>, Option<FinalOut>), String>
    {
        Self::routed_inner(gpu, layers, streams, positions, eps, slabs, final_spec, mrope, None)
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn routed_tree(gpu: &Linear, layers: &mut [Route<'_>], streams: &[&[f32]], pos: usize, eps: f32,
                              slabs: &[*mut c_void], final_spec: Option<FinalSpec<'_>>,
                              tree: &TreeMeta)
        -> Result<(usize, Vec<RoutedInput>, Option<FinalOut>), String>
    {
        let positions = [pos];
        Self::routed_inner(gpu, layers, streams, &positions, eps, slabs, final_spec, None, Some(tree))
    }

    #[expect(clippy::too_many_arguments)]
    fn routed_inner(gpu: &Linear, layers: &mut [Route<'_>], streams: &[&[f32]], positions: &[usize], eps: f32,
                    slabs: &[*mut c_void], final_spec: Option<FinalSpec<'_>>,
                    mrope: Option<MropeChunk<'_>>, tree: Option<&TreeMeta>)
        -> Result<(usize, Vec<RoutedInput>, Option<FinalOut>), String>
    {
        if !(1..=MAX_ROUTED_ROWS).contains(&streams.len()) || !(1..=Self::MAX_DEPTH).contains(&layers.len()) || !eps.is_finite() || eps <= 0. {
            return Err("invalid Qwen4 routed span".into());
        }
        let channels = streams[0].len();
        let sequences = layers[0].states.len();
        if !(1..=MAX_ROUTED_ROWS).contains(&sequences) || positions.len() != sequences || !streams.len().is_multiple_of(sequences)
            || streams.iter().any(|x| x.len() != channels || !all_finite(x)) {
            return Err("invalid Qwen4 routed inputs".into());
        }
        let span = streams.len() / sequences;
        if !(1..=MAX_SINGLE_SPAN).contains(&span) {
            return Err("invalid Qwen4 routed span".into());
        }
        let width = channels / 4;
        let experts = layers[0].binding.experts();
        if experts > 4096 { return Ok((0, Vec::new(), None)); }
        let n_rows = streams.len();
        let mut scratch = gpu.scratch.borrow_mut();
        if scratch.residual.len() < n_rows * channels { scratch.residual.resize(n_rows * channels, 0.); }
        if scratch.inject.len() < n_rows * 4 { scratch.inject.resize(n_rows * 4, 0.); }
        if scratch.logits.len() < n_rows * experts { scratch.logits.resize(n_rows * experts, 0.); }
        if scratch.shared.len() < n_rows { scratch.shared.resize(n_rows, 0.); }
        if scratch.outputs.len() < n_rows * width { scratch.outputs.resize(n_rows * width, 0.); }
        let slot_stride = n_rows * 9;
        let total_slots = layers.len() * slot_stride;
        if scratch.ids.len() < total_slots { scratch.ids.resize(total_slots, 0); }
        if scratch.scores.len() < total_slots { scratch.scores.resize(total_slots, 0.); }
        let mut targets = [RoutedRow {
            residual: ptr::null_mut(), inject: ptr::null_mut(),
            logits: ptr::null_mut(), shared: ptr::null_mut(), failure: 0,
        }; MAX_ROUTED_ROWS];
        let mut out_ptrs = [ptr::null_mut(); MAX_ROUTED_ROWS];
        let mut in_ptrs = [ptr::null(); MAX_ROUTED_ROWS];
        for i in 0..n_rows {
            in_ptrs[i] = streams[i].as_ptr();
            // SAFETY: scratch buffers are sized >= n_rows * stride and borrowed through FFI completion.
            unsafe {
                out_ptrs[i] = scratch.outputs.as_mut_ptr().add(i * width);
                targets[i] = RoutedRow {
                    residual: scratch.residual.as_mut_ptr().add(i * channels),
                    inject: scratch.inject.as_mut_ptr().add(i * 4),
                    logits: scratch.logits.as_mut_ptr().add(i * experts),
                    shared: scratch.shared.as_mut_ptr().add(i),
                    failure: 0,
                };
            }
        }
        let mut work = std::mem::take(&mut scratch.work);
        work.clear();
        scratch.selected.clear();
        for layer in layers.iter_mut() {
            if let Some((_, table)) = &mut layer.cache {
                table.selected_start = 0;
                table.selected_end = 0;
            }
            let selector = layer.binding.selector();
            let (attention_ptr, mixers_ptr, dynamic, norm_ptrs, norm_buf) = match &layer.binding {
                RouteBinding::Cached(b) => {
                    if b.experts != experts { break; }
                    if channels == 0 || !channels.is_multiple_of(4) || b.channels != channels || b.width != width {
                        scratch.work = work;
                        return Err("invalid Qwen4 routed mixer or gate dimensions".into());
                    }
                    let first = layer.states.iter().next().ok_or("missing routed state")?;
                    let first_shape = first.shape;
                    let first_base = Shape { pos: 0, ..first_shape };
                    if layer.states.len() != sequences
                        || layer.states.iter().zip(positions.iter()).any(|(s, &pr)| {
                            s.poisoned || Shape { pos: 0, ..s.shape } != first_base
                                || pr != s.shape.pos as usize || pr + span > s.max_pos
                        })
                    {
                        scratch.work = work;
                        return Err("inconsistent routed attention states".into());
                    }
                    (b.attention.as_ptr(), b.mixers.as_ptr(), None, [ptr::null(); 2], b.norm_bufs)
                }
                RouteBinding::Dynamic { attention: attn_mats, attention_len, mixers, norms, norm_bufs, .. } => {
                    let attn_packed = attn_mats[..*attention_len].iter().all(|m| m.as_ref().is_some_and(|m| m.packed.is_some()));
                    if mixers[6].rows != experts || !attn_packed || mixers.iter().any(|m| m.packed.is_none()) { break; }
                    if channels == 0 || !channels.is_multiple_of(4) || norms.iter().any(|w| w.len() != channels)
                        || (mixers[6].width, mixers[7].width, mixers[7].rows) != (width, width, 1) {
                        scratch.work = work;
                        return Err("invalid Qwen4 routed mixer or gate dimensions".into());
                    }
                    for trio in mixers[..6].chunks_exact(3) {
                        if (trio[0].width, trio[0].rows) != (channels, 4) || trio[1].width != channels
                            || (trio[2].width, trio[2].rows) != (trio[1].rows, channels) {
                            scratch.work = work;
                            return Err("invalid Qwen4 hyperconnection dimensions".into());
                        }
                    }
                    let mut jobs = [NativeProjection::zeroed(); 8];
                    for (dst, m) in jobs.iter_mut().zip(mixers.iter()) {
                        *dst = NativeProjection::matrix(m)?;
                    }
                    for i in [1, 4] { jobs[i].layout.silu_scale = 0.25; }
                    let first_shape = layer.states.iter().next().ok_or("missing routed state")?.shape;
                    let first_base = Shape { pos: 0, ..first_shape };
                    if layer.states.len() != sequences
                        || layer.states.iter().zip(positions.iter()).any(|(s, &pr)| {
                            s.poisoned || Shape { pos: 0, ..s.shape } != first_base
                                || pr != s.shape.pos as usize || pr + span > s.max_pos
                        })
                    {
                        scratch.work = work;
                        return Err("inconsistent routed attention states".into());
                    }
                    // The same input streams were validated once before the layer loop.
                    let attention = layer.states.iter().next().unwrap()
                        .projections_arr(&attn_mats[..*attention_len], span, width, positions[0], 1.)?;
                    let norm_buf = norm_bufs.map(|b| b.map_or(ptr::null_mut(), |p| p.handle.as_ptr()));
                    let boxed = Box::new((attention, jobs));
                    let a_ptr = boxed.0.as_ptr();
                    let m_ptr = boxed.1.as_ptr();
                    (a_ptr, m_ptr, Some(boxed), norms.each_ref().map(|w| w.as_ptr()), norm_buf)
                }
            };
            let mut hidden = 0;
            let mut moe_flags = 0u32;
            if let Some((_, table)) = &layer.cache {
                if (table.table_buf.is_none() && table.addrs.len() != experts + 1)
                    || table.hidden == 0 || table.hidden > 4_194_304
                    || selector != Some((table.k, table.normalize)) {
                    return Err("invalid resident expert table".into());
                }
                hidden = table.hidden;
                moe_flags = table.flags;
            }
            let cache = if let Some((k, normalize)) = selector {
                if experts > 256 || !(1..=8).contains(&k) || k > experts || width > 4_194_304 {
                    return Err("invalid resident expert selection".into());
                }
                Some(CachedExperts {
                    shape: [width as u32, hidden as u32, experts as u32, k as u32, u32::from(normalize), moe_flags],
                    addrs: ptr::null(), table_buf: ptr::null_mut(), resources: ptr::null(), resource_count: 0,
                    ids: ptr::null_mut(), scores: ptr::null_mut(), selected: false, completed: false,
                })
            } else { None };
            let (ple_key, ple_value, ple) = if let Some(p) = &layer.ple {
                if p.states.len() != sequences || p.pos.len() != sequences
                    || p.embed_dim == 0 || p.embeds.len() != streams.len() * p.embed_dim
                    || !all_finite(&p.embeds)
                    || p.kernel == 0 || p.ring_cap < (p.kernel - 1) * p.dilation + MAX_SINGLE_SPAN
                {
                    scratch.work = work;
                    return Err("invalid GPU PLE route descriptor".into());
                }
                let (kp, vp, nk_buf, nq_buf, nc_buf, cw_buf) = match &p.binding {
                    PleBinding::Cached(b) => (b.key_proj, b.value_proj, b.norm_key_buf, b.norm_query_buf, b.norm_conv_buf, b.conv_w_buf),
                    PleBinding::Dynamic { key_proj, value_proj, norm_key_buf, norm_query_buf, norm_conv_buf, conv_w_buf } => {
                        if key_proj.packed.is_none() || value_proj.packed.is_none()
                            || (key_proj.width, key_proj.rows) != (p.embed_dim, channels)
                            || (value_proj.width, value_proj.rows) != (p.embed_dim, width)
                        {
                            scratch.work = work;
                            return Err("invalid GPU PLE route descriptor".into());
                        }
                        (
                            NativeProjection::matrix(key_proj)?,
                            NativeProjection::matrix(value_proj)?,
                            norm_key_buf.handle.as_ptr(),
                            norm_query_buf.handle.as_ptr(),
                            norm_conv_buf.handle.as_ptr(),
                            conv_w_buf.handle.as_ptr(),
                        )
                    }
                };
                let mut pos_arr = [0u32; 64];
                pos_arr[..sequences].copy_from_slice(&p.pos);
                let pl = PleLayer {
                    states: [ptr::null_mut(); 64],
                    pos: pos_arr,
                    key_proj: ptr::null(),
                    value_proj: ptr::null(),
                    embeds: p.embeds.as_ptr(),
                    norm_key_buf: nk_buf,
                    norm_query_buf: nq_buf,
                    norm_conv_buf: nc_buf,
                    conv_w_buf: cw_buf,
                    embed_dim: p.embed_dim as u32,
                    kernel: p.kernel as u32,
                    dilation: p.dilation as u32,
                    ring_cap: p.ring_cap as u32,
                    eps,
                };
                (Some(kp), Some(vp), Some(pl))
            } else {
                (None, None, None)
            };
            let chain = RouteChain {
                jobs: ptr::null(),
                norm: norm_ptrs,
                norm_buf,
                rows: targets.as_mut_ptr(),
                eps,
            };
            work.push(RouteWork { attention_ptr, mixers_ptr, _dynamic: dynamic, cache, chain, ple_key, ple_value, ple });
            if layer.cache.is_none() { break; }
        }
        if work.is_empty() { scratch.work = work; return Ok((0, Vec::new(), None)); }
        let mut descriptors = std::mem::take(&mut scratch.descriptors);
        descriptors.clear();
        for (li, (layer, slot)) in layers.iter_mut().zip(&mut work).enumerate() {
            let (first, peers) = layer.states.split_first_mut().ok_or("missing routed state")?;
            let mut item = first.descriptor_ptr(gpu, slot.attention_ptr, 1.);
            item.sequences = sequences;
            item.seq_pos[0] = positions[0] as u32;
            for (i, state) in peers.enumerate() {
                state.bind_pool(gpu);
                item.logs[i + 1] = state.log();
                item.kv[i + 1] = state.kv_view();
                item.states[i + 1] = &mut state.memory;
                item.seq_pos[i + 1] = positions[i + 1] as u32;
                item.qsa_raw_states[i + 1] = &mut state.qsa_raw_k;
                item.qsa_block_states[i + 1] = &mut state.qsa_block_k;
                if state.from_backup {
                    item.sources[i + 1] = state.backup;
                    item.qk_slots[i + 1] = state.backup_qk_slot;
                } else {
                    item.qk_slots[i + 1] = state.qk_slot;
                }
            }
            slot.chain.jobs = slot.mixers_ptr;
            item.chain = &slot.chain;
            if let Some(cache) = &mut slot.cache {
                // Selectors without a resident table have hidden=0 and read no planes.
                if let Some((_, table)) = layer.cache.as_ref() {
                    cache.addrs = if table.addrs.is_empty() { ptr::null() } else { table.addrs.as_flattened().as_ptr() };
                    cache.table_buf = table.table_buf.as_ref().map_or(ptr::null_mut(), |p| p.handle.as_ptr());
                    cache.resources = table.resources.as_ptr();
                    cache.resource_count = table.resources.len();
                }
                // SAFETY: scratch.ids/scores have >= layers.len() * slot_stride entries.
                unsafe {
                    cache.ids = scratch.ids.as_mut_ptr().add(li * slot_stride);
                    cache.scores = scratch.scores.as_mut_ptr().add(li * slot_stride);
                }
                item.cache = cache;
            }
            if let Some(buf) = &mut layer.capture {
                buf.resize(streams.len() * width, 0.);
                item.capture = buf.as_mut_ptr();
            }
            if let (Some(ple_route), Some(ple_native), Some(kp), Some(vp)) =
                (&mut layer.ple, &mut slot.ple, &slot.ple_key, &slot.ple_value)
            {
                for (r, state) in ple_route.states.iter_mut().enumerate() {
                    state.bind_pool(gpu);
                    ple_native.states[r] = state.ptr_mut();
                }
                ple_native.key_proj = kp as *const NativeProjection;
                ple_native.value_proj = vp as *const NativeProjection;
                item.ple = ple_native as *const PleLayer;
            }
            if item.shape.conv == 0 {
                if let Some(mc) = mrope {
                    if sequences == 1 && mc.pos.len() >= span * 3 {
                        item.mrope_pos = mc.pos.as_ptr();
                        item.qsa_blk_mrope_pos = mc.qsa_blk_pos.map_or(ptr::null(), |b| b.as_ptr());
                        item.mrope_axis_lo = mc.axis_bits[0];
                        item.mrope_axis_hi = mc.axis_bits[1];
                    }
                }
            }
            descriptors.push(item);
        }
        // Prepare optional fused final mixer (+ optional greedy lm_head) when
        // every layer in this span is bound and final weights are GPU-packed.
        let tail_down;
        let tail_up;
        let mut tail_head = None;
        let mut tail_tokens = [0u32; MAX_ROUTED_ROWS];
        let mut tail_head_count = 0usize;
        let mut tail_storage = None;
        let mut tail_need_hidden = true;
        let mut tail_need_pre_mixer = false;
        if work.len() == layers.len() {
            match final_spec.as_ref() {
                Some(FinalSpec::Cached { bindings: b, head_last_only, need_hidden, need_pre_mixer })
                    if b.channels == channels && b.width == width =>
                {
                    tail_down = b.down;
                    tail_up = b.up;
                    let hidden_len = streams.len() * width;
                    if scratch.tail_hidden.len() < hidden_len {
                        scratch.tail_hidden.resize(hidden_len, 0.);
                    }
                    tail_need_pre_mixer = *need_pre_mixer;
                    if tail_need_pre_mixer {
                        let pre_len = streams.len() * channels;
                        if scratch.tail_pre_mixer.len() < pre_len {
                            scratch.tail_pre_mixer.resize(pre_len, 0.);
                        }
                    }
                    if let Some(head_np) = b.lm_head {
                        tail_head = Some(head_np);
                        tail_head_count = if *head_last_only { sequences } else { streams.len() };
                    }
                    tail_need_hidden = *need_hidden || tail_head.is_none();
                    tail_storage = Some(FinalTail {
                        down: &tail_down,
                        up: &tail_up,
                        norm: ptr::null(),
                        norm_buf: b.norm_buf,
                        lm_head: tail_head.as_ref().map_or(ptr::null(), |p| p as *const _),
                        tokens: if tail_head.is_some() { tail_tokens.as_mut_ptr() } else { ptr::null_mut() },
                        hidden: scratch.tail_hidden.as_mut_ptr(),
                        pre_mixer: if tail_need_pre_mixer { scratch.tail_pre_mixer.as_mut_ptr() } else { ptr::null_mut() },
                        eps,
                        head_last_only: *head_last_only,
                        need_hidden: tail_need_hidden,
                        completed: false,
                        head_completed: false,
                    });
                }
                Some(FinalSpec::Dynamic { down, up, norm, norm_buf, lm_head, head_last_only, need_hidden, need_pre_mixer })
                    if down.packed.is_some() && up.packed.is_some()
                        && norm.len() == channels && down.width == channels
                        && up.rows == channels && up.width == down.rows =>
                {
                    tail_down = NativeProjection::matrix(down)?;
                    tail_up = NativeProjection::matrix(up)?;
                    let hidden_len = streams.len() * width;
                    if scratch.tail_hidden.len() < hidden_len {
                        scratch.tail_hidden.resize(hidden_len, 0.);
                    }
                    tail_need_pre_mixer = *need_pre_mixer;
                    if tail_need_pre_mixer {
                        let pre_len = streams.len() * channels;
                        if scratch.tail_pre_mixer.len() < pre_len {
                            scratch.tail_pre_mixer.resize(pre_len, 0.);
                        }
                    }
                    if let Some(m) = lm_head.as_ref() {
                        if m.packed.is_some() && m.width == width && m.rows > 0 && m.rows <= 4_194_304 {
                            tail_head = Some(NativeProjection::matrix(m)?);
                            tail_head_count = if *head_last_only { sequences } else { streams.len() };
                        }
                    }
                    tail_need_hidden = *need_hidden || tail_head.is_none();
                    tail_storage = Some(FinalTail {
                        down: &tail_down,
                        up: &tail_up,
                        norm: norm.as_ptr(),
                        norm_buf: norm_buf.map_or(ptr::null_mut(), |p| p.handle.as_ptr()),
                        lm_head: tail_head.as_ref().map_or(ptr::null(), |p| p as *const _),
                        tokens: if tail_head.is_some() { tail_tokens.as_mut_ptr() } else { ptr::null_mut() },
                        hidden: scratch.tail_hidden.as_mut_ptr(),
                        pre_mixer: if tail_need_pre_mixer { scratch.tail_pre_mixer.as_mut_ptr() } else { ptr::null_mut() },
                        eps,
                        head_last_only: *head_last_only,
                        need_hidden: tail_need_hidden,
                        completed: false,
                        head_completed: false,
                    });
                }
                _ => {}
            }
        }
        let tail_ptr = tail_storage.as_mut().map_or(ptr::null_mut(), |t| t as *mut FinalTail);
        if scratch.error_buf.len() < 4096 { scratch.error_buf.resize(4096, 0); }
        scratch.error_buf[0] = 0;
        // SAFETY: work, targets, scratch buffers, optional tail_storage/projections and
        // borrowed route tables remain fixed through synchronous FFI completion.
        let mut advanced = 0;
        let tree_ptr = tree.map_or(ptr::null(), |t| t as *const TreeMeta);
        let ok = unsafe {
            emlx_attention_apply_tree(gpu.handle.as_ptr(), descriptors.as_ptr(), descriptors.len(),
                in_ptrs.as_ptr(), out_ptrs.as_ptr(), n_rows, slabs.as_ptr(), slabs.len(),
                tail_ptr, tree_ptr, &mut advanced, scratch.error_buf.as_mut_ptr().cast(), scratch.error_buf.len())
        };
        let n_desc = descriptors.len();
        descriptors.clear();
        scratch.descriptors = descriptors;
        if !ok {
            work.clear();
            scratch.work = work;
            for layer in &mut layers[..n_desc] {
                for state in layer.states.iter_mut() { state.poisoned = true; }
            }
            return Err(metal_error(&scratch.error_buf));
        }
        if advanced > n_desc { work.clear(); scratch.work = work; return Err("invalid attention prefix".into()); }
        if advanced == 0 { work.clear(); scratch.work = work; return Ok((0, Vec::new(), None)); }
        let complete = work[advanced - 1].cache.as_ref().is_some_and(|cache| cache.completed);
        let fused_done = complete && advanced == layers.len()
            && tail_storage.as_ref().is_some_and(|t| t.completed);
        let mut rows: Vec<RoutedInput> = if fused_done {
            (0..n_rows).map(|_| RoutedInput {
                complete: true, failure: None, residual: Vec::new(), x: Vec::new(),
                inject: [0.; 4], logits: Vec::new(), shared: 0., selection: None,
            }).collect()
        } else {
            (0..n_rows).map(|i| {
                let mut inject = [0.; 4];
                inject.copy_from_slice(&scratch.inject[i * 4..(i + 1) * 4]);
                RoutedInput {
                    complete,
                    failure: None,
                    residual: scratch.residual[i * channels..(i + 1) * channels].to_vec(),
                    x: if complete { Vec::new() } else { scratch.outputs[i * width..(i + 1) * width].to_vec() },
                    inject,
                    logits: if complete { Vec::new() } else { scratch.logits[i * experts..(i + 1) * experts].to_vec() },
                    shared: if complete { 0. } else { scratch.shared[i] },
                    selection: None,
                }
            }).collect()
        };
        // Validate host-selected gates as well as native flags before queuing
        // *any* fallback row. One bad token invalidates that entire history.
        if fused_done {
            for (group, flags) in rows.chunks_mut(span).zip(targets[..n_rows].chunks(span)) {
                let error = match flags.iter().find(|f| f.failure != 0) {
                    Some(bad) if bad.failure == 1 => "non-finite attention projection or mixer",
                    Some(_) => "non-finite resident expert projection or router",
                    None => continue,
                };
                for row in group { row.failure = Some(error); }
            }
        } else {
            for (group, flags) in rows.chunks_mut(span).zip(targets[..n_rows].chunks(span)) {
                let error = match flags.iter().find(|f| f.failure != 0) {
                    Some(bad) if bad.failure == 1 => "non-finite attention projection or mixer",
                    Some(_) => "non-finite resident expert projection or router",
                    None if group.iter().any(|row| !row.shared.is_finite() ||
                        !row.logits.iter().chain(&row.inject).chain(&row.residual).chain(&row.x).all(|v| v.is_finite()))
                        => "non-finite Qwen4 residual or router projection",
                    None => continue,
                };
                for row in group { row.failure = Some(error); }
            }
        }
        {
            let RoutedScratch { ids: ref scratch_ids, scores: ref scratch_scores, selected: ref mut scratch_selected, .. } = *scratch;
            for (li, (layer, slot)) in layers.iter_mut().zip(work.iter()).take(advanced).enumerate() {
                for (state, group) in layer.states.iter_mut().zip(rows.chunks(span)) {
                    state.shape.pos += span as u32;
                    if state.shape.conv > 1 {
                        state.qk_slot = if state.from_backup { 0 } else { state.qk_slot ^ 1 };
                    }
                    state.from_backup = false;
                    state.poisoned = group[0].failure.is_some();
                }
                let Some(native) = slot.cache.as_ref().filter(|c| c.selected) else { continue };
                let stride = native.shape[3] as usize + 1;
                let ids_slice = &scratch_ids[li * slot_stride..li * slot_stride + n_rows * stride];
                let scores_slice = &scratch_scores[li * slot_stride..li * slot_stride + n_rows * stride];
                for ((row, group), scores) in rows.iter_mut().zip(ids_slice.chunks_exact(stride)).zip(scores_slice.chunks_exact(stride)) {
                    if row.failure.is_some() { continue; }
                    if group[0] as usize != experts || group[1..].iter().any(|&id| id as usize >= experts) {
                        work.clear();
                        scratch.work = work;
                        return Err("invalid resident selection".into());
                    }
                    if native.completed {
                        let (_, table) = layer.cache.as_mut().ok_or("missing resident table")?;
                        let chosen = &group[1..];
                        if table.selected_end == table.selected_start {
                            table.selected_start = scratch_selected.len();
                        }
                        scratch_selected.extend_from_slice(chosen);
                        table.selected_end = scratch_selected.len();
                    } else {
                        if !scores.iter().all(|v| v.is_finite()) {
                            work.clear();
                            scratch.work = work;
                            return Err("invalid resident scores".into());
                        }
                        row.shared = scores[0];
                        row.selection = Some(group[1..].iter().zip(&scores[1..]).map(|(&id, &p)| (id as usize, p)).collect());
                    }
                }
            }
        }
        work.clear();
        scratch.work = work;
        let final_out = tail_storage.and_then(|t| {
            if !t.completed || advanced != layers.len() || rows.iter().any(|r| r.failure.is_some()) {
                return None;
            }
            let pre_mixer = if tail_need_pre_mixer {
                let pm = &scratch.tail_pre_mixer[..streams.len() * channels];
                if !all_finite(pm) {
                    return None;
                }
                pm.chunks_exact(channels).map(|c| c.to_vec()).collect()
            } else {
                Vec::new()
            };
            if t.head_completed && !tail_need_hidden {
                return Some(FinalOut { hidden: Vec::new(), tokens: Some(tail_tokens[..tail_head_count].to_vec()), pre_mixer });
            }
            let th = &scratch.tail_hidden[..streams.len() * width];
            if !all_finite(th) {
                return None;
            }
            let hidden = th.chunks_exact(width).map(|c| c.to_vec()).collect();
            let tokens = t.head_completed.then(|| tail_tokens[..tail_head_count].to_vec());
            Some(FinalOut { hidden, tokens, pre_mixer })
        });
        Ok((advanced, rows, final_out))
    }

    fn projections_arr(&self, matrices: &[Option<Matrix<'_>>], span: usize, width: usize, pos: usize, offset: f32)
        -> Result<[NativeProjection; 5], String>
    {
        let s = &self.shape;
        let qsa = self.qsa;
        if self.poisoned { return Err("invalid resident state after failed submission".into()); }
        if !(1..=MAX_SINGLE_SPAN).contains(&span) || pos != s.pos as usize || pos + span > self.max_pos || !offset.is_finite() {
            return Err(format!("invalid resident attention input at position {pos}"));
        }
        let k = (s.nk * s.dk) as usize;
        let v = (s.heads * s.dv) as usize;
        let heads = s.heads as usize;
        let has_qsa = s.conv == 0 && qsa.block_topk > 0;
        let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
        if matrices.len() != expected.len() + 1 + usize::from(has_qsa) {
            return Err("invalid attention projection count".into());
        }
        let mut jobs = [NativeProjection::zeroed(); 5];
        for (i, m) in matrices.iter().enumerate() {
            let m = m.as_ref().ok_or("missing attention projection")?;
            let (rows, cols) = if has_qsa && i == 4 {
                (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
            } else {
                match expected.get(i) {
                    Some(&rows) => (rows, width),
                    None => (width, v),
                }
            };
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!("invalid attention projection {i}, expected [{rows}, {cols}]"));
            }
            jobs[i] = NativeProjection::matrix(m)?;
        }
        Ok(jobs)
    }

    fn projections(&self, matrices: &[Matrix<'_>], span: usize, width: usize, pos: usize, offset: f32)
        -> Result<Vec<NativeProjection>, String>
    {
        let s = &self.shape;
        let qsa = self.qsa;
        if self.poisoned { return Err("invalid resident state after failed submission".into()); }
        if !(1..=MAX_SINGLE_SPAN).contains(&span) || pos != s.pos as usize || pos + span > self.max_pos || !offset.is_finite() {
            return Err(format!("invalid resident attention input at position {pos}"));
        }
        let k = (s.nk * s.dk) as usize;
        let v = (s.heads * s.dv) as usize;
        let heads = s.heads as usize;
        let has_qsa = s.conv == 0 && qsa.block_topk > 0;
        let expected: &[usize] = if s.conv == 0 { &[2 * v, k, k] } else { &[2 * k + v, v, heads, heads] };
        if matrices.len() != expected.len() + 1 + usize::from(has_qsa) {
            return Err("invalid attention projection count".into());
        }
        let mut jobs = Vec::with_capacity(matrices.len());
        for (i, m) in matrices.iter().enumerate() {
            let (rows, cols) = if has_qsa && i == 4 {
                (((qsa.n_heads + 1) * qsa.head_dim) as usize, width)
            } else {
                match expected.get(i) {
                    Some(&rows) => (rows, width),
                    None => (width, v),
                }
            };
            if (m.rows, m.width) != (rows, cols) {
                return Err(format!("invalid attention projection {i}, expected [{rows}, {cols}]"));
            }
            jobs.push(NativeProjection::matrix(m)?);
        }
        Ok(jobs)
    }
}

// SAFETY: descriptors must come from the checked builders above; each
// borrowed allocation and memory slot must remain live until submission ends.
unsafe fn submit(gpu: &Linear, layers: &[AttentionLayer], xs: &[&[f32]], width: usize,
                 slabs: &[*mut c_void], tail: *mut FinalTail)
    -> Result<(usize, Vec<Vec<f32>>), String>
{
        let mut output = vec![vec![0.; width]; xs.len()];
        let mut inputs = [ptr::null(); MAX_ROUTED_ROWS];
        let mut outputs = [ptr::null_mut(); MAX_ROUTED_ROWS];
        for i in 0..xs.len() {
            inputs[i] = xs[i].as_ptr();
            outputs[i] = output[i].as_mut_ptr();
        }
        let mut error = [0_u8; 4096];
        let mut advanced = 0;
        // SAFETY: inputs span width floats (4 * width for routed residuals),
        // outputs are distinct, and the synchronous call owns private state.
        // routed() keeps all layer descriptors, norm slices and disjoint output
        // pointers live, and checks their dimensions before this call. The
        // optional cache borrows expert slab and shared handles through completion.
        let ok = unsafe {
            emlx_attention_apply(gpu.handle.as_ptr(), layers.as_ptr(), layers.len(), inputs.as_ptr(),
                outputs.as_ptr(), xs.len(), slabs.as_ptr(), slabs.len(), tail, &mut advanced,
                error.as_mut_ptr().cast(), error.len())
        };
        if !ok { return Err(metal_error(&error)); }
        if advanced > layers.len() { return Err("invalid attention prefix".into()); }
        if layers[0].chain.is_null() && !output.iter().flatten().all(|v| v.is_finite()) {
            return Err("non-finite attention output".into());
        }
        Ok((advanced, output))
}

impl Drop for State {
    fn drop(&mut self) {
        for memory in [self.memory, self.backup, self.qsa_raw_k, self.qsa_block_k] {
            // SAFETY: each non-null slot owns one distinct retained private buffer.
            if !memory.is_null() { unsafe { emlx_pool_recycle(self.pool, memory) }; }
        }
        if !self.pool.is_null() { unsafe { emlx_pool_release(self.pool) }; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::Dtype;

    fn scalar_chain(conv: u32) -> State {
        State::new(Shape {
            nk: 1, heads: 1, dk: 1, dv: 1, conv, gate: 1, rotary: 0,
            pos: 0, eps: 1e-6, theta: 10000., offset: 0., rope_delta: 0, temperature: Default::default(),
        }, vec![1.; if conv == 0 { 2 } else { 6 }]).unwrap()
    }

    fn column(data: &[u8]) -> Matrix<'_> {
        Matrix { width: 1, rows: data.len() / 4, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
    }

    #[test]
    fn four_row_delta_span_matches_independent_rows_and_shifted_taps() {
        let gpu = Linear::new().unwrap();
        let run = |dv: usize, conv: usize, span: usize| {
            // Repeat one value channel per head: RMS and the selected output
            // are unchanged. A leading zero tap exercises generic convolution.
            let channels = 256 + 2 * dv;
            let taps = [0., -0.5, 0.125, 0.75, 1.];
            let mut weights = taps[5 - conv..].repeat(channels);
            weights.extend([0.75, -0.25, 0.5, 0.125]);
            weights.extend(vec![1.; dv]);
            let mut state = State::new(Shape {
                nk: 1, heads: 2, dk: 128, dv: dv as u32, conv: conv as u32, gate: 0,
                rotary: 0, pos: 0, eps: 1e-6, theta: 1., offset: 0., rope_delta: 0, temperature: Default::default(),
            }, weights).unwrap();
            let encode = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
            let mut qkv: Vec<_> = (0..256).map(|i| (i as f32 * 0.081).cos()).collect();
            qkv.extend(vec![0.4; dv]);
            qkv.extend(vec![-0.7; dv]);
            let qkv = encode(qkv);
            let z = encode(vec![0.6; 2 * dv]);
            let b = encode(vec![-0.5, 0.3]);
            let mut out = vec![0.; 2 * dv];
            out[0] = 1.;
            out[2 * dv - 1] = -0.25;
            let out = encode(out);
            let jobs = [column(&qkv), column(&z), column(&b), column(&b),
                Matrix { width: 2 * dv, rows: 1, ..column(&out) }];
            let inputs = [[1.], [-0.5], [0.2], [0.6], [1.5], [-2.], [1.], [3.], [-1.]];
            let xs = inputs.each_ref().map(|x| x.as_slice());
            let mut result = Vec::new();
            for chunk in xs.chunks(span) {
                result.extend(state.steps(&gpu, &jobs, chunk, result.len(), 0.).unwrap());
            }
            result
        };
        let expected = run(1, 5, 1);
        assert!(expected.iter().any(|row| row[0].abs() > 0.1));
        assert_eq!(run(4, 4, 8), expected);
        assert_eq!(run(128, 4, 1), expected);
        assert_eq!(run(128, 4, 2), expected);
        assert_eq!(run(128, 4, 3), expected);
        assert_eq!(run(128, 4, 8), expected);
    }

    #[test]
    fn packed_attention_output_preserves_every_lane_and_tail() {
        use crate::linear::Affine;
        let gpu = Linear::new().unwrap();
        let (width, values) = (1024, 256);
        let codes: Vec<_> = (0..width * values / 2).map(|i| (i * 13 + i / 37) as u8).collect();
        let scales = 0x3c00_u16.to_le_bytes().repeat(width * values / 64);
        let biases = 0xbd60_u16.to_le_bytes().repeat(width * values / 64);
        let affine = Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases });
        let packed = gpu.pack(values, &codes, affine, 1 << 20).unwrap();
        let inputs: Vec<Vec<_>> = (0..11).map(|t| (0..width)
            .map(|j| ((j + t * 7) as f32 * 0.49).sin()).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        for conv in [0, 1] {
            let rows = if conv == 0 { vec![512, 128, 128] } else { vec![512, 256, 2, 2] };
            let data: Vec<u8> = (0..512 * width).flat_map(|i| ((i * 31 + i / 13) as f32).sin().to_le_bytes()).collect();
            let run = |batch, binding| {
                let mut state = State::new(Shape {
                    nk: 1, heads: 2, dk: 128, dv: 128, conv, gate: 1, rotary: 0,
                    pos: 0, eps: 1e-6, theta: 10000., offset: 0., rope_delta: 0, temperature: Default::default(),
                }, vec![0.1; if conv == 0 { 256 } else { 644 }]).unwrap();
                let mut jobs: Vec<_> = rows.iter().map(|&rows| Matrix {
                    width, rows, ..column(&data[..rows * width * 4])
                }).collect();
                jobs.push(Matrix { width: values, rows: width, dtype: Dtype::U32, data: &codes, affine, packed: binding, quant: None, native_quant: None });
                let mut out = Vec::new();
                for chunk in xs.chunks(batch) {
                    out.extend(state.steps(&gpu, &jobs, chunk, out.len(), 0.).unwrap());
                }
                out
            };
            let expected = run(1, None);
            assert_ne!(expected[0], expected[1]);
            for n in [4, 6, 8, 11] {
                assert!(run(n, Some(&packed)) == expected, "conv={conv} span={n}");
            }
        }
    }

    #[test]
    fn delta_repair_matches_serial_after_split_windows_and_log_budget_miss() {
        let gpu = Linear::new().unwrap();
        for (dk, dv, conv) in [(128, 128, 4), (37, 5, 6), (64, 4, 1)] {
            let (nk, heads) = (2, 4);
            let channels = 2 * nk * dk + heads * dv;
            let data = |len: u32, freq: f32| (0..len).map(|i| (i as f32 * freq + 0.3).sin()).collect::<Vec<_>>();
            let make = || State::new(Shape {
                nk, heads, dk, dv, conv, gate: 0, rotary: 0, pos: 0, eps: 1e-6, theta: 1., offset: 0., rope_delta: 0, temperature: Default::default(),
            }, data(channels * conv + 2 * heads + dv, 0.31)).unwrap();
            let (mut candidate, mut serial) = (make(), make());
            let bytes = |n, f| data(n, f).into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
            let qkv = bytes(channels, 0.4);
            let z = bytes(heads * dv, 0.7);
            let a = bytes(heads, 0.25);
            let out = bytes(heads * dv, 0.19);
            let jobs = [column(&qkv), column(&z), column(&a), column(&a),
                Matrix { width: (heads * dv) as usize, rows: 1, ..column(&out) }];
            let inputs = [[1.], [-0.5], [0.2], [0.6], [1.5], [-2.], [1.], [3.], [-1.]];
            let xs = inputs.each_ref().map(|x| x.as_slice());
            let mut start = 0;
            for keep in [1, 3, 5, 8, 2, 9] {
                let span = xs.len();
                assert!(State::save(&gpu, std::iter::once(&mut candidate), start).unwrap());
                let budget = if keep == 2 { 1 } else { 1 << 20 };
                let recorded = State::record(&gpu, std::iter::once(&mut candidate), start, span, budget, None);
                assert_eq!(recorded, keep != 2);
                for (i, chunk) in xs.chunks(4).enumerate() {
                    candidate.steps(&gpu, &jobs, chunk, start + 4 * i, 0.).unwrap();
                }
                if recorded {
                    State::accept(&gpu, std::iter::once(&mut candidate), start, span, keep).unwrap();
                } else {
                    candidate.restore(start);
                    candidate.steps(&gpu, &jobs, &xs[..keep], start, 0.).unwrap();
                }
                for (i, &x) in xs[..keep].iter().enumerate() {
                    serial.step(&gpu, &jobs, x, start + i, 0.).unwrap();
                }
                start += keep;
                for x in [[-0.8], [0.13], [1.6]] {
                    assert_eq!(candidate.step(&gpu, &jobs, &x, start, 0.).unwrap(),
                               serial.step(&gpu, &jobs, &x, start, 0.).unwrap(), "dk={dk} keep={keep} pos={start}");
                    start += 1;
                }
            }
        }
    }

    #[test]
    fn unavailable_delta_spare_leaves_every_live_layer_unchanged() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let qkv = [one; 3].concat();
        let jobs = [column(&qkv), column(&one), column(&one), column(&one), column(&one)];
        let mut live = scalar_chain(1);
        let mut reference = scalar_chain(1);
        for state in [&mut live, &mut reference] { state.step(&gpu, &jobs, &[1.], 0, 0.).unwrap(); }
        let original = live.memory;
        // A nil Metal source makes the second reservation return nil without
        // exhausting real device memory. The first spare must be released.
        let mut unavailable = scalar_chain(1);
        unavailable.shape.pos = 1;
        assert!(!State::save(&gpu, [&mut live, &mut unavailable].into_iter(), 1).unwrap());
        assert_eq!(live.memory, original);
        assert!(live.backup.is_null() && !live.from_backup);
        assert_eq!(live.step(&gpu, &jobs, &[-1.], 1, 0.).unwrap(), reference.step(&gpu, &jobs, &[-1.], 1, 0.).unwrap());
    }

    #[test]
    fn failed_recurrent_submission_cannot_replay_an_advanced_history() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let huge = f32::MAX.to_le_bytes();
        let qkv = [one; 3].concat();
        let jobs = [column(&qkv), column(&one), column(&huge), column(&one), column(&one)];
        let mut state = scalar_chain(1);
        state.step(&gpu, &jobs, &[0.], 0, 0.).unwrap();
        assert!(state.step(&gpu, &jobs, &[2.], 1, 0.).unwrap_err().contains("non-finite"));
        let waits = gpu.waits();
        assert!(state.step(&gpu, &jobs, &[0.], 1, 0.).is_err());
        assert_eq!(gpu.waits(), waits);
    }

    #[test]
    fn resident_gates_cannot_hide_projection_overflow() {
        let gpu = Linear::new().unwrap();
        let one = 1_f32.to_le_bytes();
        let huge = f32::MAX.to_le_bytes();
        let q = [one, huge].concat();
        let qkv = [one; 3].concat();
        for (conv, projections) in [
            (0, vec![column(&q), column(&one), column(&one), column(&one)]),
            (1, vec![column(&qkv), column(&one), column(&huge), column(&one), column(&one)]),
        ] {
            let before = gpu.waits();
            let error = scalar_chain(conv).step(&gpu, &projections, &[2.], 0, 0.).unwrap_err();
            assert!(error.contains("non-finite"), "{error}");
            assert_eq!(gpu.waits() - before, 1);
            let error = scalar_chain(conv).steps(&gpu, &projections, &[&[0.], &[2.]], 0, 0.).unwrap_err();
            assert!(error.contains("non-finite"), "{error}");
            assert_eq!(gpu.waits() - before, 2);
        }
    }

    #[test]
    fn resident_gqa_rejects_bad_inputs_before_dispatch_and_accepts_last_position() {
        let gpu = Linear::new().unwrap();
        let mut state = scalar_chain(0);
        let one = 1_f32.to_le_bytes();
        let q = [one, 0_f32.to_le_bytes()].concat();
        let jobs = [column(&q), column(&one), column(&one), column(&one)];
        assert!(state.step(&gpu, &jobs[..3], &[1.], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[1., 1.], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[f32::NAN], 0, 0.).is_err());
        assert!(state.step(&gpu, &jobs, &[1.], 1, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.][..]; MAX_SINGLE_SPAN + 1], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.], &[1., 2.]], 0, 0.).is_err());
        assert!(state.steps(&gpu, &jobs, &[&[1.], &[f32::NAN]], 0, 0.).is_err());
        assert_eq!(gpu.waits(), 0);
        for pos in 0..2048 {
            if pos == 2047 { assert!(state.steps(&gpu, &jobs, &[&[1.][..]; 2], pos, 0.).is_err()); }
            let out = state.step(&gpu, &jobs, &[1.], pos, 0.).unwrap();
            assert!((out[0] - 0.5).abs() < 5e-5, "position {pos}: {out:?}");
        }
        assert!(state.step(&gpu, &jobs, &[1.], 2048, 0.).is_err());
        assert_eq!(gpu.waits(), 2048);
    }

    #[test]
    fn resident_gqa_flash_matches_exact_attention_past_2048() {
        let gpu = Linear::new().unwrap();
        let (nk, heads, dk, rotary, eps, theta) = (1usize, 2usize, 4usize, 2usize, 1e-6f32, 10000.0f32);
        let qk_norm = vec![1.0f32; 2 * dk];
        let mut state = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 1, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default(),
            },
            qk_norm,
        ).unwrap();
        state.set_max_pos(4096);

        // Width = 4, Q+gate = 16x4, K = 4x4, V = 4x4, O = 4x8 (simple deterministic weights).
        let q_w: Vec<f32> = (0..16 * 4).map(|i| ((i % 7) as f32 - 3.0) * 0.15).collect();
        let k_w: Vec<f32> = (0..4 * 4).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let v_w: Vec<f32> = (0..4 * 4).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let o_w: Vec<f32> = (0..4 * 8).map(|i| ((i % 9) as f32 - 4.0) * 0.12).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (qb, kb, vb, ob) = (to_bytes(&q_w), to_bytes(&k_w), to_bytes(&v_w), to_bytes(&o_w));
        fn mat(rows: usize, width: usize, data: &[u8]) -> Matrix<'_> {
            Matrix { rows, width, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
        }
        let jobs = [mat(16, 4, &qb), mat(4, 4, &kb), mat(4, 4, &vb), mat(4, 8, &ob)];

        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let rms_rope = |src: &[f32], pos: usize| -> Vec<f32> {
            let ss: f32 = src.iter().map(|v| v * v).sum::<f32>() / dk as f32;
            let sc = (ss + eps).sqrt().recip();
            let mut out: Vec<f32> = src.iter().map(|&v| v * sc).collect();
            let pairs = rotary / 2;
            for i in 0..pairs {
                let angle = pos as f32 * theta.powf(-(i as f32) / pairs as f32);
                let (sn, cs) = angle.sin_cos();
                let (a, b) = (out[i], out[i + pairs]);
                out[i] = a * cs - b * sn;
                out[i + pairs] = b * cs + a * sn;
            }
            out
        };

        let total = 2112usize; // 2112 > 2048 -> exercises 8+ tiles of gqa_flash + partial tail!
        let xs: Vec<[f32; 4]> = (0..total).map(|t| {
            let f = t as f32;
            [(f * 0.013).sin(), (f * 0.029).cos(), ((t % 17) as f32 - 8.0) * 0.1, 0.5]
        }).collect();

        // Maintain CPU KV cache to verify the post-2048 gqa_flash outputs against exact math.
        let mut cpu_k: Vec<Vec<f32>> = Vec::with_capacity(total);
        let mut cpu_v: Vec<Vec<f32>> = Vec::with_capacity(total);
        #[expect(clippy::needless_range_loop)]
        for t in 0..total {
            cpu_k.push(rms_rope(&matvec(&k_w, 4, 4, &xs[t]), t));
            cpu_v.push(matvec(&v_w, 4, 4, &xs[t]));
        }

        let mut pos = 0;
        while pos < total {
            let end = (pos + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos..end].iter().map(|x| x.as_slice()).collect();
            let outs = state.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
            if end > 2047 {
                // Verify both boundary (2047) and gqa_flash tiles (2048..2112).
                for (j, actual) in outs.iter().enumerate() {
                    let t = pos + j;
                    if t < 2047 { continue; }
                    let qg = matvec(&q_w, 16, 4, &xs[t]);
                    let mut attn = vec![0.0f32; heads * dk];
                    let inv_sqrt_dk = (dk as f32).sqrt().recip();
                    for h in 0..heads {
                        let qh = rms_rope(&qg[2 * h * dk..(2 * h + 1) * dk], t);
                        let gate = &qg[(2 * h + 1) * dk..(2 * h + 2) * dk];
                        let mut scores = Vec::with_capacity(t + 1);
                        let mut max_s = f32::NEG_INFINITY;
                        #[expect(clippy::needless_range_loop)]
                        for s_idx in 0..=t {
                            let dot: f32 = (0..dk).map(|d| qh[d] * cpu_k[s_idx][d]).sum();
                            let sc = dot * inv_sqrt_dk;
                            max_s = max_s.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        for d in 0..dk {
                            let mix: f32 = (0..=t).map(|s_idx| (scores[s_idx] / denom) * cpu_v[s_idx][d]).sum();
                            let sig = 1.0 / (1.0 + (-gate[d]).exp());
                            attn[h * dk + d] = mix * sig;
                        }
                    }
                    let expected = matvec(&o_w, 4, 8, &attn);
                    let err = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 1e-4, "gqa_flash mismatch at pos {t}: err={err} actual={actual:?} expected={expected:?}");
                }
            }
            pos = end;
        }

        // Also validate FP16 KV storage (gate == 2) across >2048 positions against exact FP32 attention.
        let mut state16 = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 2, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default(),
            },
            vec![1.0f32; 2 * dk],
        ).unwrap();
        state16.set_max_pos(4096);
        let mut pos16 = 0;
        while pos16 < total {
            let end = (pos16 + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos16..end].iter().map(|x| x.as_slice()).collect();
            let outs = state16.steps(&gpu, &jobs, &refs, pos16, 0.0).unwrap();
            if end > 2047 {
                for (j, actual) in outs.iter().enumerate() {
                    let t = pos16 + j;
                    if t < 2047 { continue; }
                    let qg = matvec(&q_w, 16, 4, &xs[t]);
                    let mut attn = vec![0.0f32; heads * dk];
                    let inv_sqrt_dk = (dk as f32).sqrt().recip();
                    for h in 0..heads {
                        let qh = rms_rope(&qg[2 * h * dk..(2 * h + 1) * dk], t);
                        let gate = &qg[(2 * h + 1) * dk..(2 * h + 2) * dk];
                        let mut scores = Vec::with_capacity(t + 1);
                        let mut max_s = f32::NEG_INFINITY;
                        #[expect(clippy::needless_range_loop)]
                        for s_idx in 0..=t {
                            let dot: f32 = (0..dk).map(|d| qh[d] * cpu_k[s_idx][d]).sum();
                            let sc = dot * inv_sqrt_dk;
                            max_s = max_s.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        for d in 0..dk {
                            let mix: f32 = (0..=t).map(|s_idx| (scores[s_idx] / denom) * cpu_v[s_idx][d]).sum();
                            let sig = 1.0 / (1.0 + (-gate[d]).exp());
                            attn[h * dk + d] = mix * sig;
                        }
                    }
                    let expected = matvec(&o_w, 4, 8, &attn);
                    let err = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 3e-3, "gqa_flash fp16 mismatch at pos {t}: err={err} actual={actual:?} expected={expected:?}");
                }
            }
            pos16 = end;
        }
    }

    #[test]
    fn resident_gqa_int4_kv_parity() {
        let gpu = Linear::new().unwrap();
        let (nk, heads, dk, hidden, rotary, eps, theta) = (2usize, 4usize, 64usize, 64usize, 16usize, 1e-6f32, 10000.0f32);
        let qk_norm = vec![1.0f32; 2 * dk];
        let mut state_fp16 = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 2, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default(),
            },
            qk_norm.clone(),
        ).unwrap();
        let mut state_i4 = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 4, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default(),
            },
            qk_norm,
        ).unwrap();
        state_fp16.set_max_pos(4096);
        state_i4.set_max_pos(4096);

        let det = |n: usize, seed: usize, s: f32| -> Vec<f32> {
            let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
            (0..n).map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
                u * 10.0 * s
            }).collect()
        };
        let q_w = det(2 * heads * dk * hidden, 1, 0.02);
        let k_w = det(nk * dk * hidden, 2, 0.02);
        let v_w = det(nk * dk * hidden, 3, 0.02);
        let o_w = det(hidden * heads * dk, 4, 0.01);
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (qb, kb, vb, ob) = (to_bytes(&q_w), to_bytes(&k_w), to_bytes(&v_w), to_bytes(&o_w));
        fn mat(rows: usize, width: usize, data: &[u8]) -> Matrix<'_> {
            Matrix { rows, width, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
        }
        let jobs = [
            mat(2 * heads * dk, hidden, &qb),
            mat(nk * dk, hidden, &kb),
            mat(nk * dk, hidden, &vb),
            mat(hidden, heads * dk, &ob),
        ];

        let total = 2080usize;
        let xs: Vec<Vec<f32>> = (0..total).map(|t| det(hidden, t + 10, 0.12)).collect();
        let mut pos = 0usize;
        let mut max_rel_rmse = 0.0f32;
        let mut min_cos = 1.0f32;
        while pos < total {
            let end = (pos + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos..end].iter().map(|x| x.as_slice()).collect();
            let o16 = state_fp16.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
            let o4 = state_i4.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
            if pos < 64 || end > 2048 {
                for (j, (a16, a4)) in o16.iter().zip(&o4).enumerate() {
                    let t = pos + j;
                    assert!(a4.iter().all(|v| v.is_finite()), "non-finite output at pos {t}");
                    let mut se = 0.0f32;
                    let mut n16 = 0.0f32;
                    let mut n4 = 0.0f32;
                    let mut dot = 0.0f32;
                    for (&x, &y) in a16.iter().zip(a4) {
                        let d = x - y;
                        se += d * d;
                        n16 += x * x;
                        n4 += y * y;
                        dot += x * y;
                    }
                    let rel_rmse = (se / n16.max(1e-8)).sqrt();
                    let cos = dot / (n16.sqrt() * n4.sqrt()).max(1e-8);
                    let rms16 = (n16 / a16.len() as f32).sqrt();
                    let max_d = a16.iter().zip(a4).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                    max_rel_rmse = max_rel_rmse.max(rel_rmse);
                    min_cos = min_cos.min(cos);
                    let ok = if rms16 > 0.1 {
                        rel_rmse < 0.15 && cos > 0.99
                    } else {
                        max_d < 0.05
                    };
                    assert!(
                        ok,
                        "gqa_int4 vs fp16 mismatch at pos {t}: rms16={rms16:.4} max_d={max_d:.4} rel_rmse={rel_rmse:.4} cos={cos:.6} a16={:?} a4={:?}",
                        &a16[..4], &a4[..4]
                    );
                }
            }
            pos = end;
        }
        // Also assert exact pos=0 parity against CPU Q4_G32 oracle (< 1e-2 from FP16 scale/zero rounding).
        let mut s_check = State::new(
            Shape {
                nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32,
                conv: 0, gate: 4, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default(),
            },
            vec![1.0f32; 2 * dk],
        ).unwrap();
        s_check.set_max_pos(64);
        let got0 = s_check.step(&gpu, &jobs, &xs[0], 0, 0.0).unwrap();
        let mut v0: Vec<f32> = (0..nk * dk).map(|r| (0..hidden).map(|c| v_w[r * hidden + c] * xs[0][c]).sum()).collect();
        for g in (0..v0.len()).step_by(32) {
            let blk = &mut v0[g..g + 32];
            let mn = blk.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
            for val in blk.iter_mut() {
                let q = if sc > 0.0 { ((*val - mn) / sc).round_ties_even().clamp(0.0, 15.0) } else { 0.0 };
                *val = q * sc + mn;
            }
        }
        let qg0: Vec<f32> = (0..2 * heads * dk).map(|r| (0..hidden).map(|c| q_w[r * hidden + c] * xs[0][c]).sum()).collect();
        let mut attn0 = vec![0.0f32; heads * dk];
        for h in 0..heads {
            let kh = h / (heads / nk);
            for d in 0..dk {
                let sig = 1.0 / (1.0 + (-qg0[(2 * h + 1) * dk + d]).exp());
                attn0[h * dk + d] = v0[kh * dk + d] * sig;
            }
        }
        let exp0: Vec<f32> = (0..hidden).map(|r| (0..heads * dk).map(|c| o_w[r * heads * dk + c] * attn0[c]).sum()).collect();
        let oracle_err = got0.iter().zip(&exp0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(oracle_err < 1e-2, "gqa_int4 pos=0 CPU oracle mismatch: err={oracle_err}");
        eprintln!("gqa_int4 vs fp16 max_rel_rmse={max_rel_rmse:.4} min_cos={min_cos:.6} pos0_oracle_err={oracle_err:.3e} across pos=0..{total}");
    }

    #[test]
    fn resident_gqa_sub4_kv_parity() {
        let gpu = Linear::new().unwrap();
        let (nk, heads, dk, hidden, rotary, eps, theta) = (2usize, 4usize, 64usize, 64usize, 16usize, 1e-6f32, 10000.0f32);
        let qk_norm = vec![1.0f32; 2 * dk];
        let det = |n: usize, seed: usize, s: f32| -> Vec<f32> {
            let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
            (0..n).map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
                u * 10.0 * s
            }).collect()
        };
        let q_w = det(2 * heads * dk * hidden, 11, 0.02);
        let k_w = det(nk * dk * hidden, 12, 0.02);
        let v_w = det(nk * dk * hidden, 13, 0.02);
        let o_w = det(hidden * heads * dk, 14, 0.01);
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (qb, kb, vb, ob) = (to_bytes(&q_w), to_bytes(&k_w), to_bytes(&v_w), to_bytes(&o_w));
        fn mat(rows: usize, width: usize, data: &[u8]) -> Matrix<'_> {
            Matrix { rows, width, dtype: Dtype::F32, data, affine: None, packed: None, quant: None, native_quant: None }
        }
        let jobs = [
            mat(2 * heads * dk, hidden, &qb),
            mat(nk * dk, hidden, &kb),
            mat(nk * dk, hidden, &vb),
            mat(hidden, heads * dk, &ob),
        ];
        let total = 2080usize;
        let xs: Vec<Vec<f32>> = (0..total).map(|t| det(hidden, t + 100, 0.12)).collect();
        let mut s_fp16 = State::new(
            Shape { nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32, conv: 0, gate: 2, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default() },
            qk_norm.clone(),
        ).unwrap();
        s_fp16.set_max_pos(4096);
        let mut ref_outs = Vec::new();
        let mut pos = 0usize;
        while pos < total {
            let end = (pos + 16).min(total);
            let refs: Vec<&[f32]> = xs[pos..end].iter().map(|x| x.as_slice()).collect();
            let o16 = s_fp16.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
            if pos < 64 || end > 2048 { ref_outs.push((pos, o16)); }
            pos = end;
        }
        for &(gate, name, max_rmse, min_cos_req) in &[(5u32, "turbo3", 0.35f32, 0.93f32), (6u32, "polar3", 0.45f32, 0.90f32), (7u32, "qjl2", 0.68f32, 0.78f32)] {
            let mut st = State::new(
                Shape { nk: nk as u32, heads: heads as u32, dk: dk as u32, dv: dk as u32, conv: 0, gate, rotary: rotary as u32, pos: 0, eps, theta, offset: 0.0, rope_delta: 0, temperature: Default::default() },
                qk_norm.clone(),
            ).unwrap();
            st.set_max_pos(4096);
            let mut pos = 0usize;
            let mut ref_i = 0usize;
            let mut max_rel_rmse = 0.0f32;
            let mut min_cos = 1.0f32;
            while pos < total {
                let end = (pos + 16).min(total);
                let refs: Vec<&[f32]> = xs[pos..end].iter().map(|x| x.as_slice()).collect();
                let o = st.steps(&gpu, &jobs, &refs, pos, 0.0).unwrap();
                if pos < 64 || end > 2048 {
                    let (_, ref o16) = ref_outs[ref_i];
                    ref_i += 1;
                    for (j, (a16, aq)) in o16.iter().zip(&o).enumerate() {
                        assert!(aq.iter().all(|v| v.is_finite()), "{name} non-finite at pos {}", pos + j);
                        let (mut se, mut n16, mut nq, mut dot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for (&x, &y) in a16.iter().zip(aq) {
                            se += (x - y) * (x - y);
                            n16 += x * x;
                            nq += y * y;
                            dot += x * y;
                        }
                        let rmse = (se / n16.max(1e-8)).sqrt();
                        let cos = dot / (n16.sqrt() * nq.sqrt()).max(1e-8);
                        max_rel_rmse = max_rel_rmse.max(rmse);
                        min_cos = min_cos.min(cos);
                        let rms16 = (n16 / a16.len() as f32).sqrt();
                        if rms16 > 0.1 {
                            assert!(rmse < max_rmse && cos > min_cos_req, "{name} pos={} rmse={rmse:.4} cos={cos:.6}", pos + j);
                        }
                    }
                }
                pos = end;
            }
            eprintln!("gqa_{name} vs fp16 max_rel_rmse={max_rel_rmse:.4} min_cos={min_cos:.6} across pos=0..{total}");
        }
    }

    #[test]
    fn qwen4_routed_large_batch_and_mixed_pos_matches_serial() {
        use crate::linear::Affine;
        let gpu = Linear::new().unwrap();
        let (width, channels, hidden) = (1024usize, 4096usize, 512usize);
        let (nk, heads, dk, dv, rotary) = (2u32, 4u32, 256u32, 256u32, 64u32);
        let (experts, k, hc_down_rows) = (256usize, 4usize, 256usize);
        let eps = 1e-6_f32;
        let base_shape = Shape {
            nk, heads, dk, dv, conv: 0, gate: 2, rotary, pos: 0, eps, theta: 10000.0, offset: 0.0, rope_delta: 0, temperature: Default::default(),
        };
        let qk_norm = vec![0.1_f32; (2 * dk) as usize];
        let mk_bf16 = |n: usize, seed: usize, scale: f32| -> Vec<u8> {
            (0..n).flat_map(|i| {
                let v = (((i.wrapping_mul(17) + seed * 31) % 13) as f32 - 6.0) * scale;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            }).collect()
        };
        let mk_u4 = |rows: usize, cols: usize, seed: usize, sc_val: f32| {
            let codes: Vec<u8> = (0..rows * cols / 2)
                .map(|i| ((i.wrapping_mul(29) + seed * 19 + i / 7) & 0xff) as u8)
                .collect();
            let ng = rows * (cols / 64);
            let scales = mk_bf16(ng, seed + 3, sc_val);
            let biases = mk_bf16(ng, seed + 7, sc_val * 0.5);
            let packed = gpu.pack(cols, &codes, Some(Affine {
                bits: 4, group: 64, dtype: Dtype::BF16, scales: &scales, biases: &biases,
            }), 16 << 20).unwrap();
            (codes, scales, biases, packed)
        };
        fn mk_mat<'a>(
            rows: usize, cols: usize, data: &'a [u8], scales: &'a [u8], biases: &'a [u8],
            packed: &'a super::super::Packed,
        ) -> Matrix<'a> {
            Matrix {
                rows, width: cols, dtype: Dtype::U32, data,
                affine: Some(Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales, biases }),
                packed: Some(packed), quant: None, native_quant: None,
            }
        }

        // Attention matrices: Q (2*heads*dk=2048), K (512), V (512), O (1024x1024)
        let q = mk_u4(2 * (heads * dk) as usize, width, 1, 0.002);
        let kk = mk_u4((nk * dk) as usize, width, 2, 0.002);
        let v = mk_u4((nk * dk) as usize, width, 3, 0.002);
        let o = mk_u4(width, (heads * dk) as usize, 4, 0.002);

        // Mixer + router matrices (all 4-bit g64 BF16)
        let m0 = mk_u4(4, channels, 5, 0.001);
        let m1 = mk_u4(hc_down_rows, channels, 6, 0.001);
        let m2 = mk_u4(channels, hc_down_rows, 7, 0.001);
        let m3 = mk_u4(4, channels, 8, 0.001);
        let m4 = mk_u4(hc_down_rows, channels, 9, 0.001);
        let m5 = mk_u4(channels, hc_down_rows, 10, 0.001);
        let r_gate = mk_u4(experts, width, 11, 0.002);
        let s_gate = mk_u4(1, width, 12, 0.002);

        let n_unique = 4usize;
        let mut exp_bufs = Vec::with_capacity(n_unique);
        for e in 0..n_unique {
            let g = mk_u4(hidden, width, 20 + e * 3, 0.002);
            let u = mk_u4(hidden, width, 21 + e * 3, 0.002);
            let d = mk_u4(width, hidden, 22 + e * 3, 0.002);
            exp_bufs.push((g, u, d));
        }
        let mut addrs = Vec::with_capacity(experts + 1);
        let mut resources = Vec::with_capacity(n_unique * 3);
        for (g, u, d) in &exp_bufs {
            resources.push(g.3.handle.as_ptr());
            resources.push(u.3.handle.as_ptr());
            resources.push(d.3.handle.as_ptr());
        }
        for e in 0..=experts {
            let (g, u, d) = &exp_bufs[e % n_unique];
            addrs.push([g.3.gpu_addr, u.3.gpu_addr, d.3.gpu_addr]);
        }
        let norm0: Cow<'_, [f32]> = Cow::Owned(vec![0.05_f32; channels]);
        let norm1: Cow<'_, [f32]> = Cow::Owned(vec![0.05_f32; channels]);
        let expert_names = [String::new(), String::new(), String::new()];

        let make_binding = || RouteBinding::Dynamic {
            attention: [
                Some(mk_mat(2 * (heads * dk) as usize, width, &q.0, &q.1, &q.2, &q.3)),
                Some(mk_mat((nk * dk) as usize, width, &kk.0, &kk.1, &kk.2, &kk.3)),
                Some(mk_mat((nk * dk) as usize, width, &v.0, &v.1, &v.2, &v.3)),
                Some(mk_mat(width, (heads * dk) as usize, &o.0, &o.1, &o.2, &o.3)),
                None,
            ],
            attention_len: 4,
            mixers: [
                mk_mat(4, channels, &m0.0, &m0.1, &m0.2, &m0.3),
                mk_mat(hc_down_rows, channels, &m1.0, &m1.1, &m1.2, &m1.3),
                mk_mat(channels, hc_down_rows, &m2.0, &m2.1, &m2.2, &m2.3),
                mk_mat(4, channels, &m3.0, &m3.1, &m3.2, &m3.3),
                mk_mat(hc_down_rows, channels, &m4.0, &m4.1, &m4.2, &m4.3),
                mk_mat(channels, hc_down_rows, &m5.0, &m5.1, &m5.2, &m5.3),
                mk_mat(experts, width, &r_gate.0, &r_gate.1, &r_gate.2, &r_gate.3),
                mk_mat(1, width, &s_gate.0, &s_gate.1, &s_gate.2, &s_gate.3),
            ],
            norms: [norm0.clone(), norm1.clone()],
            norm_bufs: [None, None],
            selector: Some((k, true)),
        };
        let make_cache = || Some((&expert_names, ResidentExperts {
            addrs: Cow::Borrowed(&addrs),
            table_buf: None,
            slot_map: None,
            resources: Cow::Borrowed(&resources),
            hidden,
            k,
            normalize: true,
            flags: 0,
            selected_start: 0,
            selected_end: 0,
        }));

        for bsz in [16usize, 32, 48] {
            let positions: Vec<usize> = (0..bsz).map(|r| (r * 3) % 13).collect();
            let make_state = || {
                let mut s = State::new(base_shape, qk_norm.clone()).unwrap();
                s.set_max_pos(64);
                s
            };
            let mut bat_states: Vec<State> = (0..bsz).map(|_| make_state()).collect();
            let mut ser_states: Vec<State> = (0..bsz).map(|_| make_state()).collect();

            // Warm each sequence up to its own starting position pos_r.
            for r in 0..bsz {
                for p in 0..positions[r] {
                    let warm_x: Vec<f32> = (0..channels)
                        .map(|j| (((r * 17 + p * 31 + j) as f32) * 0.037).sin() * 0.2)
                        .collect();
                    let mut route_b = [Route {
                        states: SmallStates::single(&mut bat_states[r]),
                        binding: make_binding(), cache: make_cache(), capture: None, ple: None,
                    }];
                    let (_, out_b, _) = State::routed(&gpu, &mut route_b, &[warm_x.as_slice()], &[p], eps, &[], None, None).unwrap();
                    assert!(out_b[0].complete && out_b[0].failure.is_none());
                    let mut route_s = [Route {
                        states: SmallStates::single(&mut ser_states[r]),
                        binding: make_binding(), cache: make_cache(), capture: None, ple: None,
                    }];
                    let (_, out_s, _) = State::routed(&gpu, &mut route_s, &[warm_x.as_slice()], &[p], eps, &[], None, None).unwrap();
                    assert!(out_s[0].complete && out_s[0].failure.is_none());
                }
            }

            let xs_owned: Vec<Vec<f32>> = (0..bsz)
                .map(|r| (0..channels).map(|j| (((r * 13 + j) as f32) * 0.051).cos() * 0.25).collect())
                .collect();
            let xs: Vec<&[f32]> = xs_owned.iter().map(Vec::as_slice).collect();

            // Serial reference
            let mut expected = Vec::with_capacity(bsz);
            for r in 0..bsz {
                let mut route_s = [Route {
                    states: SmallStates::single(&mut ser_states[r]),
                    binding: make_binding(), cache: make_cache(), capture: None, ple: None,
                }];
                let (_, out_s, _) = State::routed(&gpu, &mut route_s, &[xs[r]], &[positions[r]], eps, &[], None, None).unwrap();
                assert!(out_s[0].complete && out_s[0].failure.is_none());
                expected.push(out_s[0].residual.clone());
            }

            // Batched call (MUST be exactly 1 GPU wait)
            let before_waits = gpu.waits();
            let (first, rest) = bat_states.split_first_mut().unwrap();
            let mut ss = SmallStates::single(first);
            for s in rest.iter_mut() { ss.push(s); }
            let mut route_b = [Route {
                states: ss, binding: make_binding(), cache: make_cache(), capture: None, ple: None,
            }];
            let (adv, out_b, _) = State::routed(&gpu, &mut route_b, &xs, &positions, eps, &[], None, None).unwrap();
            assert_eq!(gpu.waits() - before_waits, 1, "B={bsz} must execute in 1 wait");
            assert_eq!(adv, 1);
            assert_eq!(out_b.len(), bsz);
            let mut max_abs = 0.0_f32;
            for r in 0..bsz {
                assert!(out_b[r].complete && out_b[r].failure.is_none(), "B={bsz} r={r} failed: {:?}", out_b[r].failure);
                for (&a, &b) in out_b[r].residual.iter().zip(&expected[r]) {
                    assert!(a.is_finite(), "B={bsz} r={r} non-finite");
                    max_abs = max_abs.max((a - b).abs());
                }
            }
            assert!(max_abs < 1e-2, "B={bsz} mixed-pos max_abs={max_abs}");
        }
    }
}
