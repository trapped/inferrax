#![allow(dead_code)]
//! Modular, hackable GPU primitives and single-command-buffer graph tape (`OpsTape`).
//!
//! New model architectures (such as Inkling-2 / Inkling-2-Mini) compose these shared
//! primitives directly in Rust instead of duplicating Metal GEMM, MoE, Attention, or
//! normalization boilerplate. Every `OpsTape::execute` call encodes the entire sequence
//! into a single Metal command buffer (1 GPU wait per step) and automatically dispatches
//! Metal 4.1 NAX on Apple10 GPUs or Metal 3.2 `simdgroup_matrix`/SIMD on M1-M4.

pub(crate) mod kv;

use crate::linear::{Linear, NativeProjection, Packed};
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBuf {
    pub buf: *mut c_void,
    pub off: u64,
}

impl OpsBuf {
    pub const NULL: Self = Self { buf: ptr::null_mut(), off: 0 };

    pub fn from_raw(buf: *mut c_void, off: u64) -> Self {
        Self { buf, off }
    }

    pub fn from_packed(p: &Packed, off: u64) -> Self {
        Self { buf: p.handle.as_ptr(), off }
    }

    pub const fn at(self, add_off: usize) -> Self {
        Self { buf: self.buf, off: self.off + add_off as u64 }
    }
}

/// Owned Metal buffer managed by the modular ops layer (`shared` for CPU+GPU access,
/// `private` for fast GPU-only scratch / KV cache / recurrent conv states).
pub(crate) struct OpsBuffer {
    handle: *mut c_void,
    bytes: usize,
    shared: bool,
}

impl OpsBuffer {
    pub fn new(gpu: &Linear, bytes: usize, shared: bool) -> Result<Self, String> {
        let sz = bytes.max(256);
        let handle = unsafe { emlx_ops_buf_new(gpu.handle_ptr(), sz, shared) };
        if handle.is_null() {
            return Err(format!("Metal ops buffer allocation failed ({sz} bytes, shared={shared})"));
        }
        Ok(Self { handle, bytes: sz, shared })
    }

    pub fn as_buf(&self) -> OpsBuf {
        OpsBuf { buf: self.handle, off: 0 }
    }

    pub fn at(&self, byte_off: usize) -> OpsBuf {
        OpsBuf { buf: self.handle, off: byte_off as u64 }
    }

    pub fn raw(&self) -> *mut c_void {
        self.handle
    }

    pub fn gpu_address(&self) -> u64 {
        unsafe { emlx_ops_buf_gpu_address(self.handle) }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn zero(&self, gpu: &Linear) {
        unsafe { emlx_ops_buf_zero(gpu.handle_ptr(), self.handle, self.bytes) };
    }

    pub fn zero_many(gpu: &Linear, bufs: &[&OpsBuffer]) {
        if bufs.is_empty() {
            return;
        }
        let ptrs: Vec<*mut c_void> = bufs.iter().map(|b| b.handle).collect();
        let sizes: Vec<usize> = bufs.iter().map(|b| b.bytes).collect();
        unsafe { emlx_ops_buf_zero_many(gpu.handle_ptr(), ptrs.as_ptr(), sizes.as_ptr(), bufs.len()) };
    }

    pub fn as_slice<T: Copy>(&self, len: usize) -> &[T] {
        assert!(self.shared, "OpsBuffer::as_slice requires shared buffer");
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        let ptr = unsafe { emlx_ops_buf_contents(self.handle) } as *const T;
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self, len: usize) -> &mut [T] {
        assert!(self.shared, "OpsBuffer::as_mut_slice requires shared buffer");
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        let ptr = unsafe { emlx_ops_buf_contents(self.handle) } as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

impl Drop for OpsBuffer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { emlx_ops_buf_release(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsNormParams {
    pub count: u32,
    pub dim: u32,
    pub has_gamma: u32,
    pub has_resid: u32,
    pub eps: f32,
    pub norm_offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsL2ClipParams {
    pub count: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub has_scale: u32,
    pub base_pos: u32,
    pub threshold: f32,
    pub eps: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsConvParams {
    pub count: u32,
    pub channels: u32,
    pub n_heads: u32,
    pub has_resid: u32,
    pub inv_scale: f32,
    pub save_hist: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsAttnResParams {
    pub count: u32,
    pub dim: u32,
    pub n_blocks: u32,
    pub has_partial: u32,
    pub n_queries: u32,
    pub normalize_values: u32,
    pub pre_normalized: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsAttnParams {
    pub count: u32,
    pub base_pos: u32,
    pub nq: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub has_sink: u32,
    pub has_gate: u32,
    pub kv_int8: u32,
    pub scale: f32,
    pub splits: u32,
    pub k_clip_thresh: f32,
    pub v_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsRouteParams {
    pub count: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub use_sigmoid: u32,
    pub has_bias: u32,
    pub route_scale: f32,
    pub top_p: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMoeParams {
    pub count: u32,
    pub top_k: u32,
    pub hidden: u32,
    pub inter: u32,
    pub fmt: u32,
    pub act_mode: u32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub n_experts: u32,
    pub fixed_buckets: u32,
    pub tile_m: u32,
    pub fuse_flags: u32,
    pub norm_eps: f32,
    pub conv_inv_scale: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsQrClipParams {
    pub count: u32,
    pub nq: u32,
    pub q_hd: u32,
    pub r_hd: u32,
    pub base_pos: u32,
    pub q_thresh: f32,
    pub r_thresh: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsLogitParams {
    pub vocab: u32,
    pub unpadded_vocab: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsMixNormParams {
    pub count: u32,
    pub dim: u32,
    pub n_taps: u32,
    pub tap_stride_rows: u32,
    pub eps: f32,
    pub alphas: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsQkRopeParams {
    pub count: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub base_pos: u32,
    pub has_norm: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub has_table: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsConvHistParams {
    pub count: u32,
    pub channels: u32,
    pub mode: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsBatchHeadParams {
    pub count: u32,
    pub cols: u32,
    pub vocab: u32,
    pub unpadded_vocab: u32,
    pub write_f16: u32,
    pub softcap: f32,
    pub n_tiles: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsDsparkStepParams {
    pub step: u32,
    pub rank: u32,
    pub hidden: u32,
    pub unpadded_vocab: u32,
    pub n_tiles: u32,
    pub softcap: f32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsMoePlanePtr {
    pub gate_addr: u64,
    pub up_addr: u64,
    pub down_addr: u64,
    pub gate_scale2: f32,
    pub up_scale2: f32,
    pub down_scale2: f32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsMoeBucket {
    pub expert_id: u32,
    pub start: u32,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeMeta {
    pub tree_mode: u32,
    pub parents: [i8; 16],
    pub depths: [u8; 16],
    pub anc_mask: [u16; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsConvRestoreItem {
    pub state_addr: u64,
    pub hist_addr: u64,
    pub ch4: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeKvLayerItem {
    pub k_addr: u64,
    pub v_addr: u64,
    pub ks_addr: u64,
    pub vs_addr: u64,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsTreeKvParams {
    pub base_pos: u32,
    pub keep: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub kv_cap: u32,
    pub sliding: u32,
    pub kv_int8: u32,
    pub pad0: u32,
    pub path: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBatchRowMeta {
    pub seq_idx: u32,
    pub pos: u32,
    pub k_lo: u32,
    pub k_hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBatchKvDesc {
    pub k_cache_addr: u64,
    pub v_cache_addr: u64,
    pub k_scales_addr: u64,
    pub v_scales_addr: u64,
    pub kv_cap: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsBatchAttnParams {
    pub total_rows: u32,
    pub n_seq: u32,
    pub nq: u32,
    pub nk: u32,
    pub head_dim: u32,
    pub sliding: u32,
    pub kv_mode: u32,
    pub has_gate: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub scale: f32,
    pub auto_gain: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union OpsParamsUnion {
    pub norm: OpsNormParams,
    pub l2clip: OpsL2ClipParams,
    pub qr_clip: OpsQrClipParams,
    pub conv: OpsConvParams,
    pub attn_res: OpsAttnResParams,
    pub attn: OpsAttnParams,
    pub route: OpsRouteParams,
    pub moe: OpsMoeParams,
    pub logit: OpsLogitParams,
    pub mix_norm: OpsMixNormParams,
    pub qk_rope: OpsQkRopeParams,
    pub conv_hist: OpsConvHistParams,
    pub batch_head: OpsBatchHeadParams,
    pub dspark: OpsDsparkStepParams,
    pub tree_kv: OpsTreeKvParams,
    pub n2: OpsN2Params,
    pub batch_attn: OpsBatchAttnParams,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct OpsN2Params {
    pub count: u32,
    pub rows: u32,
    pub cols: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub aux2: u32,
    pub f0: f32,
    pub f1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OpsCmd {
    pub op: u32,
    pub flags: u32,
    pub count: u32,
    pub aux_u32: u32,
    pub bytes: u64,
    pub b: [OpsBuf; 12],
    pub proj: NativeProjection,
    pub p: OpsParamsUnion,
}

const OP_RMS_NORM: u32 = 0;
const OP_PREP_HALF_SUM: u32 = 1;
const OP_PROJECT: u32 = 2;
const OP_L2_CLIP_SCALE: u32 = 3;
const OP_SHORT_CONV: u32 = 4;
const OP_DYN_SHORT_CONV: u32 = 5;
const OP_ATTN_RESIDUAL: u32 = 6;
const OP_MESSAGE_PAIR_NORM: u32 = 7;
const OP_MESSAGE_GATE_APPLY: u32 = 8;
const OP_SIGMOID_GATE_MUL: u32 = 9;
const OP_KV_WRITE: u32 = 10;
const OP_ATTN_FLASH: u32 = 11;
const OP_MOE_ROUTE: u32 = 12;
const OP_MOE_RUN: u32 = 13;
const OP_COPY_BUF: u32 = 14;
const OP_LOGIT_SOFTCAP_GREEDY: u32 = 15;
const OP_MESSAGE_GATE_PROJ_APPLY: u32 = 16;
const OP_PROJECT_MULTI: u32 = 17;
const OP_LM_HEAD_GREEDY: u32 = 18;
const OP_QR_CLIP_SCALE: u32 = 19;
const OP_KV_CONV_WRITE: u32 = 20;
const OP_MSG_CTRL_DOWN_BATCH: u32 = 21;
const OP_MSG_GATE_BATCH: u32 = 22;
const OP_MIX_RMS_NORM: u32 = 23;
const OP_QK_NORM_ROPE: u32 = 24;
const OP_SWIGLU_MUL: u32 = 25;
const OP_ADD_RESID: u32 = 26;
const OP_CONV_HIST: u32 = 27;
const OP_LM_HEAD_BATCH: u32 = 28;
const OP_DSPARK_STEP: u32 = 29;
const OP_TREE_ACCEPT_KV: u32 = 30;
const OP_CONV_HIST_RESTORE_BATCH: u32 = 31;
const OP_TREE_ACCEPT_KV_BATCH: u32 = 32;
const OP_LORA_ADD: u32 = 33;
const OP_N2_ROT_Q: u32 = 34;
const OP_N2_NF4_GEMV: u32 = 35;
const OP_N2_NF5_GEMV: u32 = 36;
const OP_N2_NF3_GEMV: u32 = 37;
const OP_N2_TRELLIS_GEMV: u32 = 38;
const OP_N2_MOE_TRELLIS_GU_ACT: u32 = 39;
const OP_N2_MOE_TRELLIS_DN_ACC: u32 = 40;
const OP_N2_DENSE_F16_GEMV: u32 = 41;
const OP_N2_HEAD_SCATTER_GREEDY: u32 = 42;
const OP_N2_DRAFT_TAP_MIX: u32 = 43;
const OP_N2_HEAD_SCATTER_GREEDY_MULTI: u32 = 44;
const OP_N2_RMS_ROT_Q: u32 = 45;
const OP_N2_DRAFT_ARGMAX: u32 = 46;
const OP_N2_DRAFT_EMBED_NORM: u32 = 47;
const OP_NORM_RESID_NORM: u32 = 48;
const OP_BATCH_ATTN_STAGE: u32 = 49;
const OP_LFM3_CONV: u32 = 50;
const OP_LOOP_READ: u32 = 51;
const OP_QUERY_GAIN: u32 = 52;
const OP_DEMAND_ATTENTION: u32 = 53;
const OP_DEMAND_SCORES: u32 = 54;

unsafe extern "C" {
    fn emlx_ops_buf_new(handle: *mut c_void, bytes: usize, shared: bool) -> *mut c_void;
    fn emlx_ops_buf_contents(buf: *mut c_void) -> *mut c_void;
    fn emlx_ops_buf_gpu_address(buf: *mut c_void) -> u64;
    fn emlx_ops_buf_zero(handle: *mut c_void, buf: *mut c_void, bytes: usize);
    fn emlx_ops_buf_zero_many(
        handle: *mut c_void,
        bufs: *const *mut c_void,
        bytes: *const usize,
        count: usize,
    );
    fn emlx_ops_buf_release(buf: *mut c_void);
    fn emlx_ops_execute(
        handle: *mut c_void,
        cmds: *const OpsCmd,
        cmd_count: usize,
        extra_projs: *const NativeProjection,
        extra_count: usize,
        extra_bufs: *const OpsBuf,
        extra_buf_count: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// Reusable single-command-buffer op tape builder.
#[derive(Default)]
pub(crate) struct OpsTape {
    pub temperature: crate::AttentionTemperature,
    cmds: Vec<OpsCmd>,
    extra_projs: Vec<NativeProjection>,
    extra_bufs: Vec<OpsBuf>,
}

impl OpsTape {
    pub fn with_temperature(temperature: crate::AttentionTemperature) -> Self {
        Self { temperature, ..Default::default() }
    }

    pub fn clear(&mut self) {
        self.cmds.clear();
        self.extra_projs.clear();
        self.extra_bufs.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    fn blank(op: u32) -> OpsCmd {
        OpsCmd {
            op,
            flags: 0,
            count: 0,
            aux_u32: 0,
            bytes: 0,
            b: [OpsBuf::NULL; 12],
            proj: NativeProjection::zeroed(),
            p: OpsParamsUnion {
                logit: OpsLogitParams { vocab: 0, unpadded_vocab: 0, softcap: 0.0 },
            },
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub fn rms_norm(
        &mut self,
        x: OpsBuf,
        resid: Option<OpsBuf>,
        gamma: Option<OpsBuf>,
        out: OpsBuf,
        count: usize,
        dim: usize,
        eps: f32,
        norm_offset: f32,
    ) {
        let mut c = Self::blank(OP_RMS_NORM);
        c.b[0] = x;
        c.b[1] = resid.unwrap_or(OpsBuf::NULL);
        c.b[2] = gamma.unwrap_or(OpsBuf::NULL);
        c.b[3] = out;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: u32::from(gamma.is_some()),
                has_resid: u32::from(resid.is_some()),
                eps,
                norm_offset,
            },
        };
        self.cmds.push(c);
    }

    /// Fused post-norm + in-place residual add (`resid += rms_norm(branch, post_eps) * w_post`)
    /// + optional next pre-norm (`out = rms_norm(resid, pre_eps) * w_pre`).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_resid_norm(
        &mut self,
        branch: OpsBuf,
        resid: OpsBuf,
        w_post: OpsBuf,
        w_pre: Option<OpsBuf>,
        out: Option<OpsBuf>,
        count: usize,
        dim: usize,
        post_eps: f32,
        pre_eps: f32,
    ) {
        let has_next = w_pre.is_some() && out.is_some();
        let mut c = Self::blank(OP_NORM_RESID_NORM);
        c.b[0] = branch;
        c.b[1] = resid;
        c.b[2] = w_post;
        c.b[3] = w_pre.unwrap_or(OpsBuf::NULL);
        c.b[4] = out.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: u32::from(has_next),
                has_resid: 0,
                eps: post_eps,
                norm_offset: pre_eps,
            },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_attn_stage(
        &mut self,
        q_buf: OpsBuf,
        k_buf: OpsBuf,
        v_buf: OpsBuf,
        gate_buf: Option<OpsBuf>,
        row_meta: OpsBuf,
        kv_desc: OpsBuf,
        out_buf: OpsBuf,
        params: OpsBatchAttnParams,
        kv_resources: &[OpsBuf],
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.extend_from_slice(kv_resources);
        let mut params = params;
        if params.sliding == 0 {
            params.scale *= self.temperature.gain;
            params.auto_gain = u32::from(self.temperature.auto);
        }
        let mut c = Self::blank(OP_BATCH_ATTN_STAGE);
        c.count = params.total_rows;
        c.aux_u32 = kv_resources.len() as u32;
        c.bytes = bstart as u64;
        c.b[0] = q_buf;
        c.b[1] = k_buf;
        c.b[2] = v_buf;
        c.b[3] = gate_buf.unwrap_or(OpsBuf::NULL);
        c.b[4] = row_meta;
        c.b[5] = kv_desc;
        c.b[6] = out_buf;
        c.p = OpsParamsUnion { batch_attn: params };
        self.cmds.push(c);
    }

    pub fn prep_half_sum(&mut self, x: OpsBuf, x_h: OpsBuf, x_sum: OpsBuf, count: usize, cols: usize) {
        let mut c = Self::blank(OP_PREP_HALF_SUM);
        c.count = count as u32;
        c.aux_u32 = cols as u32;
        c.b[0] = x;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        count: usize,
        use_nax: bool,
    ) {
        self.project_with_prepped_xh(proj, x_f32, x_h, x_sum, out, count, use_nax, false);
    }

    /// Avoid the half-accumulator tensor path for BF16 prefill. The tiled
    /// kernel uses the same FP32 inputs and reductions as single-token GEMV.
    pub fn project_bf16_fp32(&mut self, proj: NativeProjection, x: OpsBuf, out: OpsBuf, count: usize) {
        debug_assert!(proj.bf16_dense_raw().is_some());
        self.project(proj, x, OpsBuf::NULL, OpsBuf::NULL, out, count, false);
        self.cmds.last_mut().unwrap().flags |= 8;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_with_prepped_xh(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        count: usize,
        use_nax: bool,
        xh_prepped: bool,
    ) {
        let mut c = Self::blank(OP_PROJECT);
        c.flags = u32::from(use_nax) | (u32::from(xh_prepped) << 2);
        c.count = count as u32;
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        c.b[3] = out;
        self.cmds.push(c);
    }

    /// BF16 decode projection with fused on-the-fly RMSNorm (`gamma` + `norm_sq` from producer).
    #[expect(clippy::too_many_arguments)]
    pub fn project_bf16_norm(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        gamma: OpsBuf,
        norm_sq: OpsBuf,
        out: OpsBuf,
        count: usize,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_PROJECT);
        c.flags = 2;
        c.count = count as u32;
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[3] = out;
        c.b[4] = gamma;
        c.b[5] = norm_sq;
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: count as u32, dim: 0, has_gamma: 1, has_resid: 0, eps, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Fused multi-projection decode for 1..=8 Affine 4-bit g64 projections with per-projection
    /// `(proj, x, optional gamma, optional norm_sq, y)`, pre-normed `(x_h, x_sum)` scratch for
    /// small-batch reuse (`count = 2..=8`), and optional fused `short_conv` + `resid` + `copy` epilogue on proj 0!
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::type_complexity)]
    pub fn project_multi_fused(
        &mut self,
        items: &[(NativeProjection, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, OpsBuf)],
        x_h: OpsBuf,
        x_sum: OpsBuf,
        count: usize,
        norm_eps: f32,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, f32)>,
    ) {
        if items.is_empty() {
            return;
        }
        debug_assert!(items.len() <= 8);
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_PROJECT_MULTI);
        c.flags = 2; // has_extra_bufs
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        c.bytes = bstart as u64;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        for &(proj, x, gamma, nsq, y) in items {
            self.extra_projs.push(proj);
            self.extra_bufs.push(x);
            self.extra_bufs.push(gamma.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(nsq.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(y);
        }
        let mut inv_sc = 0.0f32;
        if let Some((cw, cs, resid, copy_dst, sc)) = conv {
            c.flags |= 4;
            c.b[3] = cw;
            c.b[4] = cs;
            if let Some(r) = resid {
                c.flags |= 8;
                c.b[5] = r;
            }
            if let Some((r, cd)) = resid.or(None).zip(copy_dst) {
                let _ = (r, cd);
            }
            if let Some(cd) = copy_dst {
                c.flags |= 16;
                c.b[6] = cd;
            }
            inv_sc = sc;
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: count as u32, dim: 0, has_gamma: 0, has_resid: 0, eps: norm_eps, norm_offset: inv_sc },
        };
        self.cmds.push(c);
    }

    /// Fused `o_proj` + static k=4 `short_conv` + optional `resid` add + optional block boundary copy!
    #[allow(clippy::too_many_arguments)]
    pub fn project_affine4_conv(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        out: OpsBuf,
        conv_w: OpsBuf,
        conv_state: OpsBuf,
        resid_for_add: Option<OpsBuf>,
        copy_src_and_dst: Option<(OpsBuf, OpsBuf)>,
        inv_scale: f32,
    ) {
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_PROJECT_MULTI);
        c.flags = 2 | 4; // has_extra_bufs | has_conv
        c.count = 1;
        c.aux_u32 = ((pstart as u32) << 8) | 1;
        c.bytes = bstart as u64;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        self.extra_projs.push(proj);
        self.extra_bufs.push(x_f32);
        self.extra_bufs.push(OpsBuf::NULL);
        self.extra_bufs.push(OpsBuf::NULL);
        self.extra_bufs.push(out);
        c.b[3] = conv_w;
        c.b[4] = conv_state;
        if let Some(r) = resid_for_add {
            c.flags |= 8;
            c.b[5] = r;
        }
        if let Some((src, dst)) = copy_src_and_dst {
            c.flags |= 16;
            c.b[5] = src;
            c.b[6] = dst;
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: 1, dim: 0, has_gamma: 0, has_resid: 0, eps: 0.0, norm_offset: inv_scale },
        };
        self.cmds.push(c);
    }

    /// Fused Q + R per-head scale + L2-clip + optional global log-length scaling in ONE dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn qr_clip_scale(
        &mut self,
        q_buf: OpsBuf,
        q_scale: OpsBuf,
        r_buf: OpsBuf,
        r_scale: OpsBuf,
        count: usize,
        nq: usize,
        q_hd: usize,
        r_hd: usize,
        base_pos: usize,
        q_thresh: f32,
        r_thresh: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        self.qr_clip_scale_tree(
            q_buf, q_scale, r_buf, r_scale, None,
            count, nq, q_hd, r_hd, base_pos, q_thresh, r_thresh, log_floor, log_alpha,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qr_clip_scale_tree(
        &mut self,
        q_buf: OpsBuf,
        q_scale: OpsBuf,
        r_buf: OpsBuf,
        r_scale: OpsBuf,
        tree_meta: Option<OpsBuf>,
        count: usize,
        nq: usize,
        q_hd: usize,
        r_hd: usize,
        base_pos: usize,
        q_thresh: f32,
        r_thresh: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        let mut c = Self::blank(OP_QR_CLIP_SCALE);
        c.b[0] = q_buf;
        c.b[1] = q_scale;
        c.b[2] = r_buf;
        c.b[3] = r_scale;
        c.b[4] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            qr_clip: OpsQrClipParams {
                count: count as u32,
                nq: nq as u32,
                q_hd: q_hd as u32,
                r_hd: r_hd as u32,
                base_pos: base_pos as u32,
                q_thresh,
                r_thresh,
                log_floor,
                log_alpha,
            },
        };
        self.cmds.push(c);
    }

    /// Fused decode / verify (count = 1..=16, linear & tree) K/V static or dynamic k=4 ShortConv
    /// + optional conv_hist save + K L2-clip + V RMSNorm + KV cache write in ONE single kernel!
    #[allow(clippy::too_many_arguments)]
    pub fn kv_conv_write_tree(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        k_w: OpsBuf,
        v_w: OpsBuf,
        k_state: OpsBuf,
        v_state: OpsBuf,
        dyn_kw: Option<OpsBuf>,
        dyn_vw: Option<OpsBuf>,
        k_hist: Option<OpsBuf>,
        v_hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        mut params: OpsAttnParams,
    ) {
        let save_hist = k_hist.is_some() && v_hist.is_some();
        params.splits = u32::from(dyn_kw.is_some()) | (u32::from(save_hist) << 1);
        let mut c = Self::blank(OP_KV_CONV_WRITE);
        c.b[0] = k_in;
        c.b[1] = v_in;
        c.b[2] = k_cache;
        c.b[3] = v_cache;
        c.b[4] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = v_scales.unwrap_or(OpsBuf::NULL);
        c.b[6] = k_w;
        c.b[7] = v_w;
        c.b[8] = k_state;
        c.b[9] = v_state;
        c.b[10] = dyn_kw.unwrap_or(OpsBuf::NULL);
        c.b[11] = dyn_vw.unwrap_or(OpsBuf::NULL);
        if save_hist || tree_meta.is_some() {
            c.flags = 1;
            c.bytes = self.extra_bufs.len() as u64;
            self.extra_bufs.push(k_hist.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(v_hist.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_conv_write(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        k_w: OpsBuf,
        v_w: OpsBuf,
        k_state: OpsBuf,
        v_state: OpsBuf,
        dyn_kw: Option<OpsBuf>,
        dyn_vw: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.kv_conv_write_tree(
            k_in, v_in, k_cache, v_cache, k_scales, v_scales, k_w, v_w, k_state, v_state,
            dyn_kw, dyn_vw, None, None, None, params,
        );
    }

    /// Multi-TG decode Block AttentionResidual with optional per-query outputs & fused RMSNorm!
    #[allow(clippy::too_many_arguments)]
    pub fn attn_residual_norm(
        &mut self,
        blocks: OpsBuf,
        partial: Option<OpsBuf>,
        queries: OpsBuf,
        outs: &[OpsBuf],
        gammas: Option<&[OpsBuf]>,
        count: usize,
        dim: usize,
        n_blocks: usize,
        normalize_values: bool,
        pre_normalized: bool,
        eps: f32,
        norm_eps: f32,
    ) {
        debug_assert!(!outs.is_empty() && outs.len() <= 4);
        let mut c = Self::blank(OP_ATTN_RESIDUAL);
        c.flags = 2; // per-query out buffers
        if gammas.is_some() {
            c.flags |= 1;
        }
        c.bytes = norm_eps.to_bits() as u64;
        c.b[0] = blocks;
        c.b[1] = partial.unwrap_or(OpsBuf::NULL);
        c.b[2] = queries;
        for (i, &ob) in outs.iter().enumerate() {
            c.b[3 + i] = ob;
        }
        if let Some(gs) = gammas {
            for (i, &gb) in gs.iter().enumerate() {
                c.b[7 + i] = gb;
            }
        }
        c.p = OpsParamsUnion {
            attn_res: OpsAttnResParams {
                count: count as u32,
                dim: dim as u32,
                n_blocks: n_blocks as u32,
                has_partial: u32::from(partial.is_some()),
                n_queries: outs.len() as u32,
                normalize_values: u32::from(normalize_values),
                pre_normalized: u32::from(pre_normalized),
                eps,
            },
        };
        self.cmds.push(c);
    }

    /// Batched single-pass MessagePairNorm + BF16 down_proj for 1..=3 controllers (count = 1..=8).
    pub fn msg_ctrl_down_batch(
        &mut self,
        items: &[(OpsBuf, OpsBuf, NativeProjection, OpsBuf, Option<OpsBuf>)],
        count: usize,
        hidden: usize,
        rank: usize,
        eps: f32,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_projs.len();
        let mut c = Self::blank(OP_MSG_CTRL_DOWN_BATCH);
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        for (k, &(x, msg, down, hid, nsq)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = nsq.unwrap_or(OpsBuf::NULL);
            self.extra_projs.push(down);
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Batched MessageController forget+gain BF16 proj + gate apply + atomic norm_sq for 1..=3 controllers (count = 1..=8).
    #[expect(clippy::type_complexity)]
    pub fn msg_gate_batch(
        &mut self,
        items: &[(OpsBuf, OpsBuf, OpsBuf, NativeProjection, NativeProjection, OpsBuf, Option<OpsBuf>)],
        count: usize,
        hidden: usize,
        rank: usize,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_projs.len();
        let bstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_MSG_GATE_BATCH);
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        c.bytes = bstart as u64;
        for (k, &(x, msg, hid, forget, gain, out, nsq)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = out;
            self.extra_projs.push(forget);
            self.extra_projs.push(gain);
            self.extra_bufs.push(nsq.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps: 0.0, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Batched single-pass MessagePairNorm + FP16 down_proj for 1..=3 Neutrino-2 controllers (#5).
    pub fn n2_msg_ctrl_down_batch_f16(
        &mut self,
        items: &[(OpsBuf, OpsBuf, OpsBuf, OpsBuf)],
        count: usize,
        hidden: usize,
        rank: usize,
        eps: f32,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_MSG_CTRL_DOWN_BATCH);
        c.flags = 1;
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        for (k, &(x, msg, down_w, hid)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = OpsBuf::NULL;
            self.extra_bufs.push(down_w);
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Batched MessageController forget+gain FP16 proj + gate apply for 1..=3 Neutrino-2 controllers (#5).
    pub fn n2_msg_gate_batch_f16(
        &mut self,
        items: &[(OpsBuf, OpsBuf, OpsBuf, OpsBuf, OpsBuf, OpsBuf)],
        count: usize,
        hidden: usize,
        rank: usize,
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 3);
        let pstart = self.extra_bufs.len();
        let mut c = Self::blank(OP_MSG_GATE_BATCH);
        c.flags = 1;
        c.count = count as u32;
        c.aux_u32 = ((pstart as u32) << 8) | (items.len() as u32);
        for (k, &(x, msg, hid, forget_w, gain_w, out)) in items.iter().enumerate() {
            c.b[k] = x;
            c.b[3 + k] = msg;
            c.b[6 + k] = hid;
            c.b[9 + k] = out;
            self.extra_bufs.push(forget_w);
            self.extra_bufs.push(gain_w);
        }
        c.p = OpsParamsUnion {
            norm: OpsNormParams { count: rank as u32, dim: hidden as u32, has_gamma: 0, has_resid: 0, eps: 0.0, norm_offset: 0.0 },
        };
        self.cmds.push(c);
    }

    /// Fused decode MoE run with optional on-the-fly RMSNorm (`gamma` + `norm_sq`),
    /// optional fused sigmoid top-K router (`route_logits` + `bias` + `route_scale`), and
    /// optional fused static k=4 `mlp_sconv` + residual add epilogue!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_run_decode_fused(
        &mut self,
        x: OpsBuf,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        out: OpsBuf,
        norm: Option<(OpsBuf, OpsBuf, f32)>,
        route: Option<(OpsBuf, Option<OpsBuf>, f32)>,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, f32)>,
        mut params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = 0;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[6] = out;
        params.fuse_flags = 0;
        if let Some((gamma, nsq, eps)) = norm {
            params.fuse_flags |= 1;
            params.norm_eps = eps;
            c.b[5] = gamma;
            c.b[7] = nsq;
        }
        if let Some((rlogits, rbias, rscale)) = route {
            let bstart = self.extra_bufs.len();
            self.extra_bufs.push(rlogits);
            self.extra_bufs.push(rbias.unwrap_or(OpsBuf::NULL));
            c.bytes = bstart as u64;
            params.fuse_flags |= 8;
            if rbias.is_some() {
                params.fuse_flags |= 16;
            }
            params.pad0 = rscale.to_bits();
        }
        if let Some((cw, cs, resid, inv_sc)) = conv {
            params.fuse_flags |= 2;
            params.conv_inv_scale = inv_sc;
            c.b[8] = cw;
            c.b[9] = cs;
            if let Some(r) = resid {
                params.fuse_flags |= 4;
                c.b[10] = r;
            }
        }
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    /// Fused multi-projection for 1..=6 projections sharing ONE input `x`.
    /// On decode (M <= 4, affine 4-bit g64), executes all projections in ONE Metal
    /// kernel launch staging `x` once into threadgroup half SRAM; on prefill, runs
    /// them concurrently with zero inter-projection barriers.
    pub fn project_multi(
        &mut self,
        items: &[(NativeProjection, OpsBuf)],
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        count: usize,
        use_nax: bool,
    ) {
        if items.is_empty() {
            return;
        }
        if items.len() == 1 {
            self.project(items[0].0, x_f32, x_h, x_sum, items[0].1, count, use_nax);
            return;
        }
        for chunk in items.chunks(6) {
            let start = self.extra_projs.len();
            let mut c = Self::blank(OP_PROJECT_MULTI);
            c.flags = u32::from(use_nax);
            c.count = count as u32;
            c.aux_u32 = ((start as u32) << 8) | (chunk.len() as u32);
            c.b[0] = x_f32;
            c.b[1] = x_h;
            c.b[2] = x_sum;
            for (k, &(proj, out)) in chunk.iter().enumerate() {
                self.extra_projs.push(proj);
                c.b[3 + k] = out;
            }
            self.cmds.push(c);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip_scale(
        &mut self,
        buf: OpsBuf,
        scale: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        threshold: f32,
        eps: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        self.l2_clip_scale_tree(
            buf, scale, None, count, n_heads, head_dim, base_pos, threshold, eps, log_floor, log_alpha,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip_scale_tree(
        &mut self,
        buf: OpsBuf,
        scale: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        threshold: f32,
        eps: f32,
        log_floor: f32,
        log_alpha: f32,
    ) {
        let mut c = Self::blank(OP_L2_CLIP_SCALE);
        c.b[0] = buf;
        c.b[1] = scale.unwrap_or(OpsBuf::NULL);
        c.b[2] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            l2clip: OpsL2ClipParams {
                count: count as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                has_scale: u32::from(scale.is_some()),
                base_pos: base_pos as u32,
                threshold,
                eps,
                log_floor,
                log_alpha,
            },
        };
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn short_conv(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        self.short_conv_tree(x, weight, state, resid, out, None, None, count, channels, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn short_conv_with_hist(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        self.short_conv_tree(x, weight, state, resid, out, hist, None, count, channels, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn short_conv_tree(
        &mut self,
        x: OpsBuf,
        weight: OpsBuf,
        state: OpsBuf,
        resid: Option<OpsBuf>,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        channels: usize,
        inv_scale: f32,
    ) {
        let mut c = Self::blank(OP_SHORT_CONV);
        c.b[0] = x;
        c.b[1] = weight;
        c.b[2] = state;
        c.b[3] = resid.unwrap_or(OpsBuf::NULL);
        c.b[4] = out;
        c.b[5] = hist.unwrap_or(OpsBuf::NULL);
        c.b[6] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            conv: OpsConvParams {
                count: count as u32,
                channels: channels as u32,
                n_heads: 1,
                has_resid: u32::from(resid.is_some()),
                inv_scale,
                save_hist: u32::from(hist.is_some()),
            },
        };
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn dyn_short_conv(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        self.dyn_short_conv_tree(x, static_w, dyn_w, state, out, None, None, count, channels, n_heads, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dyn_short_conv_with_hist(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        self.dyn_short_conv_tree(x, static_w, dyn_w, state, out, hist, None, count, channels, n_heads, inv_scale);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dyn_short_conv_tree(
        &mut self,
        x: OpsBuf,
        static_w: OpsBuf,
        dyn_w: OpsBuf,
        state: OpsBuf,
        out: OpsBuf,
        hist: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        count: usize,
        channels: usize,
        n_heads: usize,
        inv_scale: f32,
    ) {
        let mut c = Self::blank(OP_DYN_SHORT_CONV);
        c.b[0] = x;
        c.b[1] = static_w;
        c.b[2] = dyn_w;
        c.b[3] = state;
        c.b[4] = out;
        c.b[5] = hist.unwrap_or(OpsBuf::NULL);
        c.b[6] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            conv: OpsConvParams {
                count: count as u32,
                channels: channels as u32,
                n_heads: n_heads as u32,
                has_resid: 0,
                inv_scale,
                save_hist: u32::from(hist.is_some()),
            },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_residual(
        &mut self,
        blocks: OpsBuf,
        partial: Option<OpsBuf>,
        queries: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        n_blocks: usize,
        n_queries: usize,
        normalize_values: bool,
        pre_normalized: bool,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_ATTN_RESIDUAL);
        c.b[0] = blocks;
        c.b[1] = partial.unwrap_or(OpsBuf::NULL);
        c.b[2] = queries;
        c.b[3] = out;
        c.p = OpsParamsUnion {
            attn_res: OpsAttnResParams {
                count: count as u32,
                dim: dim as u32,
                n_blocks: n_blocks as u32,
                has_partial: u32::from(partial.is_some()),
                n_queries: n_queries as u32,
                normalize_values: u32::from(normalize_values),
                pre_normalized: u32::from(pre_normalized),
                eps,
            },
        };
        self.cmds.push(c);
    }

    pub fn message_pair_norm(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        pair: OpsBuf,
        count: usize,
        dim: usize,
        eps: f32,
    ) {
        let mut c = Self::blank(OP_MESSAGE_PAIR_NORM);
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = pair;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: 0,
                has_resid: 0,
                eps,
                norm_offset: 0.0,
            },
        };
        self.cmds.push(c);
    }

    pub fn message_gate_apply(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        forget: OpsBuf,
        gain: OpsBuf,
        out: OpsBuf,
        total_elems: usize,
    ) {
        let mut c = Self::blank(OP_MESSAGE_GATE_APPLY);
        c.count = total_elems as u32;
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = forget;
        c.b[3] = gain;
        c.b[4] = out;
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_proj_apply(
        &mut self,
        x: OpsBuf,
        msg: OpsBuf,
        hid: OpsBuf,
        forget_w: OpsBuf,
        gain_w: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        rank: usize,
    ) {
        let mut c = Self::blank(OP_MESSAGE_GATE_PROJ_APPLY);
        c.count = count as u32;
        c.aux_u32 = rank as u32;
        c.b[0] = x;
        c.b[1] = msg;
        c.b[2] = hid;
        c.b[3] = forget_w;
        c.b[4] = gain_w;
        c.b[5] = out;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: dim as u32,
                has_gamma: 0,
                has_resid: 0,
                eps: 0.0,
                norm_offset: 0.0,
            },
        };
        self.cmds.push(c);
    }

    pub fn loop_read(&mut self, sources: &[OpsBuf], params: OpsBuf, out: OpsBuf, count: usize, dim: usize) {
        assert!((1..=5).contains(&sources.len()));
        let mut c = Self::blank(OP_LOOP_READ);
        c.count = count as u32;
        c.aux_u32 = dim as u32;
        c.flags = sources.len() as u32;
        c.b[..sources.len()].copy_from_slice(sources);
        c.b[5] = params;
        c.b[6] = out;
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn lfm3_conv(&mut self, raw: OpsBuf, kernel: OpsBuf, history: OpsBuf, out: OpsBuf,
                     count: usize, dim: usize, accepted: usize, verify: bool) {
        let mut c = Self::blank(OP_LFM3_CONV);
        c.flags = (accepted as u32) << 1 | u32::from(verify);
        c.count = count as u32;
        c.aux_u32 = dim as u32;
        c.b[..4].copy_from_slice(&[raw, kernel, history, out]);
        self.cmds.push(c);
    }

    pub fn demand_scores(&mut self, buffers: [OpsBuf; 4], shape: crate::demandkv::Shape, len: usize) {
        let mut c = Self::blank(OP_DEMAND_SCORES);
        c.count = shape.nq as u32;
        c.aux_u32 = shape.nk as u32;
        c.flags = shape.d as u32;
        c.bytes = len as u64;
        c.b[..4].copy_from_slice(&buffers);
        self.cmds.push(c);
    }

    pub fn demand_attention(&mut self, buffers: [OpsBuf; 6], shape: crate::demandkv::Shape, len: usize) {
        let mut c = Self::blank(OP_DEMAND_ATTENTION);
        c.count = shape.nq as u32;
        c.aux_u32 = shape.nk as u32;
        c.flags = shape.d as u32;
        c.bytes = len as u64;
        c.b[..6].copy_from_slice(&buffers);
        self.cmds.push(c);
    }

    pub fn sigmoid_gate_mul(&mut self, x: OpsBuf, gate: OpsBuf, total_elems: usize, group: usize) {
        let mut c = Self::blank(OP_SIGMOID_GATE_MUL);
        c.aux_u32 = group as u32;
        c.count = total_elems as u32;
        c.b[0] = x;
        c.b[1] = gate;
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn kv_write(
        &mut self,
        k_in: OpsBuf,
        v_in: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        let mut c = Self::blank(OP_KV_WRITE);
        c.b[0] = k_in;
        c.b[1] = v_in;
        c.b[2] = k_cache;
        c.b[3] = v_cache;
        c.b[4] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = v_scales.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.attn_flash_tree(
            q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj, sinks, gate,
            out, part_ml, part_o, None, params,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_tree(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        self.attn_flash_tree_with_xh(
            q_buf, k_cache, v_cache, k_scales, v_scales, rel_q, rel_proj, sinks, gate,
            out, None, part_ml, part_o, tree_meta, params,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash_tree_with_xh(
        &mut self,
        q_buf: OpsBuf,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        rel_q: Option<OpsBuf>,
        rel_proj: Option<OpsBuf>,
        sinks: Option<OpsBuf>,
        gate: Option<OpsBuf>,
        out: OpsBuf,
        out_h: Option<OpsBuf>,
        part_ml: Option<OpsBuf>,
        part_o: Option<OpsBuf>,
        tree_meta: Option<OpsBuf>,
        params: OpsAttnParams,
    ) {
        let mut params = params;
        if params.sliding == 0 {
            let temp = self.temperature;
            if temp.auto && params.count > 1 && params.base_pos + params.count - 1 > 16384 {
                // A scalar scale cannot represent a span crossing the threshold.
                // Apply the position-dependent factor to Q before FlashAttention.
                let mut gain = Self::blank(OP_QUERY_GAIN);
                gain.b[0] = q_buf;
                gain.b[1] = tree_meta.unwrap_or(OpsBuf::NULL);
                gain.p = OpsParamsUnion { attn: params };
                self.cmds.push(gain);
                params.scale *= temp.gain;
            } else {
                params.scale *= temp.at(params.base_pos as usize);
            }
        }
        let mut c = Self::blank(OP_ATTN_FLASH);
        c.b[0] = q_buf;
        c.b[1] = k_cache;
        c.b[2] = v_cache;
        c.b[3] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[4] = v_scales.unwrap_or(OpsBuf::NULL);
        c.b[5] = rel_q.unwrap_or(OpsBuf::NULL);
        c.b[6] = rel_proj.unwrap_or(OpsBuf::NULL);
        c.b[7] = sinks.unwrap_or(OpsBuf::NULL);
        c.b[8] = gate.unwrap_or(OpsBuf::NULL);
        c.b[9] = out;
        c.b[10] = part_ml.unwrap_or(OpsBuf::NULL);
        c.b[11] = part_o.unwrap_or(OpsBuf::NULL);
        if tree_meta.is_some() || out_h.is_some() {
            c.bytes = self.extra_bufs.len() as u64;
            if tree_meta.is_some() {
                c.flags |= 1;
            }
            if out_h.is_some() {
                c.flags |= 2;
            }
            self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
            self.extra_bufs.push(out_h.unwrap_or(OpsBuf::NULL));
        }
        c.p = OpsParamsUnion { attn: params };
        self.cmds.push(c);
    }

    pub fn moe_route(
        &mut self,
        logits: OpsBuf,
        bias: Option<OpsBuf>,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        params: OpsRouteParams,
    ) {
        let mut c = Self::blank(OP_MOE_ROUTE);
        c.b[0] = logits;
        c.b[1] = bias.unwrap_or(OpsBuf::NULL);
        c.b[2] = top_ids;
        c.b[3] = top_wts;
        c.p = OpsParamsUnion { route: params };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_run(
        &mut self,
        x: OpsBuf,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        slot_out: Option<OpsBuf>,
        out: OpsBuf,
        sorted_slots: Option<OpsBuf>,
        buckets: Option<OpsBuf>,
        bucket_meta: Option<OpsBuf>,
        grid_buckets: usize,
        params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = grid_buckets as u32;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[5] = slot_out.unwrap_or(OpsBuf::NULL);
        c.b[6] = out;
        c.b[7] = sorted_slots.unwrap_or(OpsBuf::NULL);
        c.b[8] = buckets.unwrap_or(OpsBuf::NULL);
        c.b[9] = bucket_meta.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    /// Grouped small-batch MoE (`count = 1..=63`) with pre-converted FP16 `x_h`, optional fused
    /// deterministic RMSNorm (`gamma`), optional fused 1-TG sigmoid top-K router (`route_logits`,
    /// `router_bias`, `route_scale`), FP32 `slot_out` butterfly combine, and optional fused
    /// static k=4 `short_conv` + `resid` + `conv_hist` save + optional speculative `tree_meta`.
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::type_complexity)]
    pub fn moe_run_grouped_small(
        &mut self,
        x: OpsBuf,
        x_h: OpsBuf,
        norm: Option<(OpsBuf, f32)>,
        route: Option<(OpsBuf, Option<OpsBuf>, f32)>,
        conv: Option<(OpsBuf, OpsBuf, Option<OpsBuf>, Option<OpsBuf>, f32)>,
        tree_meta: Option<OpsBuf>,
        top_ids: OpsBuf,
        top_wts: OpsBuf,
        planes: OpsBuf,
        mid: OpsBuf,
        slot_out: OpsBuf,
        out: OpsBuf,
        sorted_slots: OpsBuf,
        buckets: OpsBuf,
        bucket_meta: Option<OpsBuf>,
        grid_buckets: usize,
        mut params: OpsMoeParams,
    ) {
        let mut c = Self::blank(OP_MOE_RUN);
        c.aux_u32 = grid_buckets as u32;
        c.b[0] = x;
        c.b[1] = top_ids;
        c.b[2] = top_wts;
        c.b[3] = planes;
        c.b[4] = mid;
        c.b[5] = slot_out;
        c.b[6] = out;
        c.b[7] = sorted_slots;
        c.b[8] = buckets;
        c.b[9] = bucket_meta.unwrap_or(OpsBuf::NULL);
        c.b[10] = x_h;
        if let Some((gamma, eps)) = norm {
            params.fuse_flags |= 1;
            params.norm_eps = eps;
            c.b[11] = gamma;
        }
        if conv.is_some() || route.is_some() {
            let bstart = self.extra_bufs.len();
            c.bytes = bstart as u64;
            if let Some((cw, cs, resid, hist, inv_sc)) = conv {
                self.extra_bufs.push(cw);
                self.extra_bufs.push(cs);
                self.extra_bufs.push(resid.unwrap_or(OpsBuf::NULL));
                self.extra_bufs.push(hist.unwrap_or(OpsBuf::NULL));
                self.extra_bufs.push(tree_meta.unwrap_or(OpsBuf::NULL));
                params.fuse_flags |= 2;
                params.conv_inv_scale = inv_sc;
                if resid.is_some() {
                    params.fuse_flags |= 4;
                }
                if hist.is_some() {
                    params.fuse_flags |= 256;
                }
                if tree_meta.is_some() {
                    params.fuse_flags |= 512;
                }
            } else {
                for _ in 0..5 {
                    self.extra_bufs.push(OpsBuf::NULL);
                }
            }
            if let Some((rlogits, rbias, rscale)) = route {
                self.extra_bufs.push(rlogits);
                self.extra_bufs.push(rbias.unwrap_or(OpsBuf::NULL));
                params.fuse_flags |= 8;
                if rbias.is_some() {
                    params.fuse_flags |= 16;
                }
                params.pad0 = rscale.to_bits();
            } else {
                self.extra_bufs.push(OpsBuf::NULL);
                self.extra_bufs.push(OpsBuf::NULL);
            }
        }
        c.p = OpsParamsUnion { moe: params };
        self.cmds.push(c);
    }

    pub fn copy_buf(&mut self, src: OpsBuf, dst: OpsBuf, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut c = Self::blank(OP_COPY_BUF);
        c.bytes = bytes as u64;
        c.b[0] = src;
        c.b[1] = dst;
        self.cmds.push(c);
    }

    pub fn logit_softcap_greedy(
        &mut self,
        logits: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        vocab: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let mut c = Self::blank(OP_LOGIT_SOFTCAP_GREEDY);
        c.b[0] = logits;
        c.b[1] = win_ids;
        c.b[2] = win_vals;
        c.p = OpsParamsUnion {
            logit: OpsLogitParams {
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                softcap,
            },
        };
        self.cmds.push(c);
    }

    /// Fused LM head + optional softcap + tile argmax (avoids writing full logits
    /// when only the greedy token ID is needed; falls back seamlessly for non-affine4).
    #[expect(clippy::too_many_arguments)]
    pub fn lm_head_greedy(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        logits_fallback: OpsBuf,
        vocab: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let mut c = Self::blank(OP_LM_HEAD_GREEDY);
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = win_ids;
        c.b[2] = win_vals;
        c.b[3] = logits_fallback;
        c.p = OpsParamsUnion {
            logit: OpsLogitParams {
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                softcap,
            },
        };
        self.cmds.push(c);
    }

    /// Weighted tap mixture + weighted RMSNorm over `[n_taps, tap_stride_rows, dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_rms_norm(
        &mut self,
        taps: OpsBuf,
        gamma: OpsBuf,
        out: OpsBuf,
        count: usize,
        dim: usize,
        n_taps: usize,
        tap_stride_rows: usize,
        alphas: [f32; 4],
        eps: f32,
    ) {
        let mut c = Self::blank(OP_MIX_RMS_NORM);
        c.b[0] = taps;
        c.b[1] = gamma;
        c.b[2] = out;
        c.p = OpsParamsUnion {
            mix_norm: OpsMixNormParams {
                count: count as u32,
                dim: dim as u32,
                n_taps: n_taps as u32,
                tap_stride_rows: tap_stride_rows as u32,
                eps,
                alphas,
            },
        };
        self.cmds.push(c);
    }

    /// In-place per-head RMSNorm + NeoX half-split RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &mut self,
        buf: OpsBuf,
        gamma: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        self.qk_norm_rope_ex(buf, gamma, false, None, count, n_heads, head_dim, base_pos, eps, rope_theta);
    }

    /// Extended per-head RMSNorm (none, weighted, or weightless) + optional RoPE (`rope_theta <= 0` => NoPE)
    /// with optional speculative `tree_meta` depth positions.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_ex(
        &mut self,
        buf: OpsBuf,
        gamma: Option<OpsBuf>,
        weightless_norm: bool,
        tree_meta: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        self.qk_norm_rope_table(buf, gamma, weightless_norm, tree_meta, count, n_heads,
            head_dim, base_pos, eps, rope_theta, None);
    }

    // Partial rotation still pairs coordinates across the entire head.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_table(
        &mut self,
        buf: OpsBuf,
        gamma: Option<OpsBuf>,
        weightless_norm: bool,
        tree_meta: Option<OpsBuf>,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        base_pos: usize,
        eps: f32,
        rope_theta: f32,
        table: Option<OpsBuf>,
    ) {
        let mut c = Self::blank(OP_QK_NORM_ROPE);
        c.flags = u32::from(tree_meta.is_some());
        c.b[0] = buf;
        c.b[1] = gamma.unwrap_or(OpsBuf::NULL);
        c.b[2] = tree_meta.unwrap_or(OpsBuf::NULL);
        c.b[3] = table.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            qk_rope: OpsQkRopeParams {
                count: count as u32,
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                base_pos: base_pos as u32,
                has_norm: if gamma.is_some() { 1 } else if weightless_norm { 2 } else { 0 },
                eps,
                rope_theta,
                has_table: u32::from(table.is_some()),
            },
        };
        self.cmds.push(c);
    }

    /// Vectorized `silu(gate) * up` (`total_elems` must be a multiple of 4).
    pub fn swiglu_mul(&mut self, gate: OpsBuf, up: OpsBuf, out: OpsBuf, total_elems: usize) {
        let mut c = Self::blank(OP_SWIGLU_MUL);
        c.count = (total_elems >> 2) as u32;
        c.b[0] = gate;
        c.b[1] = up;
        c.b[2] = out;
        self.cmds.push(c);
    }

    /// Vectorized in-place residual add `dst += src` (`total_elems` must be a multiple of 4).
    pub fn add_resid(&mut self, dst: OpsBuf, src: OpsBuf, total_elems: usize) {
        let mut c = Self::blank(OP_ADD_RESID);
        c.count = (total_elems >> 2) as u32;
        c.b[0] = dst;
        c.b[1] = src;
        self.cmds.push(c);
    }

    /// Save (`mode=0`) or restore (`mode=1`) ShortConv / DynShortConv rolling `[3, channels]` history.
    pub fn conv_hist(
        &mut self,
        state: OpsBuf,
        x: Option<OpsBuf>,
        hist: OpsBuf,
        count: usize,
        channels: usize,
        restore: bool,
    ) {
        let mut c = Self::blank(OP_CONV_HIST);
        c.b[0] = state;
        c.b[1] = x.unwrap_or(OpsBuf::NULL);
        c.b[2] = hist;
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: count as u32,
                channels: channels as u32,
                mode: u32::from(restore),
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Restore ShortConv / DynShortConv rolling `[3, channels]` state from 3 arbitrary history rows
    /// `rows = [r0, r1, r2]` (used for speculative tree acceptance!).
    pub fn conv_hist_rows(
        &mut self,
        state: OpsBuf,
        hist: OpsBuf,
        channels: usize,
        rows: [u8; 3],
    ) {
        let mut c = Self::blank(OP_CONV_HIST);
        c.b[0] = state;
        c.b[2] = hist;
        let packed = u32::from(rows[0]) | (u32::from(rows[1]) << 8) | (u32::from(rows[2]) << 16);
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: 3,
                channels: channels as u32,
                mode: 2,
                pad0: packed,
            },
        };
        self.cmds.push(c);
    }

    /// Single-dispatch batched ConvHist rollback across ALL conv states (192 dispatches -> 1!).
    pub fn conv_hist_restore_batch(
        &mut self,
        items_tbl: OpsBuf,
        n_items: usize,
        max_channels: usize,
        rows: [u8; 3],
        resident_bufs: &[OpsBuf],
    ) {
        let mut c = Self::blank(OP_CONV_HIST_RESTORE_BATCH);
        c.count = n_items as u32;
        c.b[0] = items_tbl;
        c.bytes = self.extra_bufs.len() as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        self.extra_bufs.extend_from_slice(resident_bufs);
        let packed = u32::from(rows[0]) | (u32::from(rows[1]) << 8) | (u32::from(rows[2]) << 16);
        c.p = OpsParamsUnion {
            conv_hist: OpsConvHistParams {
                count: 3,
                channels: max_channels as u32,
                mode: 2,
                pad0: packed,
            },
        };
        self.cmds.push(c);
    }

    /// Single-dispatch batched tree KV compaction across ALL layers (48 dispatches -> 1!).
    pub fn tree_accept_kv_batch(
        &mut self,
        items_tbl: OpsBuf,
        n_layers: usize,
        max_nk: usize,
        mut params: OpsTreeKvParams,
        resident_bufs: &[OpsBuf],
    ) {
        params.nk = max_nk as u32;
        params.pad0 = n_layers as u32;
        let mut c = Self::blank(OP_TREE_ACCEPT_KV_BATCH);
        c.b[0] = items_tbl;
        c.bytes = self.extra_bufs.len() as u64;
        c.aux_u32 = resident_bufs.len() as u32;
        self.extra_bufs.extend_from_slice(resident_bufs);
        c.p = OpsParamsUnion { tree_kv: params };
        self.cmds.push(c);
    }

    /// Weight-Space Programming low-rank update: `out += scale * B @ (A @ x)`.
    /// `a` is `[rank, in_dim]`, `b` is `[out_dim, rank]`, `rank <= 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_add(
        &mut self,
        x: OpsBuf,
        a: OpsBuf,
        b: OpsBuf,
        out: OpsBuf,
        count: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) {
        let mut c = Self::blank(OP_LORA_ADD);
        c.b[0] = x;
        c.b[1] = a;
        c.b[2] = b;
        c.b[3] = out;
        c.p = OpsParamsUnion {
            norm: OpsNormParams {
                count: count as u32,
                dim: in_dim as u32,
                has_gamma: out_dim as u32,
                has_resid: rank as u32,
                eps: scale,
                norm_offset: 0.0,
            },
        };
        self.cmds.push(c);
    }

    #[expect(clippy::too_many_arguments)]
    pub fn n2_rot_q(&mut self, x: OpsBuf, sg: OpsBuf, q: OpsBuf, out: OpsBuf, count: usize, qdim: usize, hdim: usize) {
        let mut c = Self::blank(OP_N2_ROT_Q);
        c.b[0] = x; c.b[1] = sg; c.b[2] = q; c.b[3] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: hdim as u32, cols: qdim as u32, ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_nf_gemv(&mut self, bits: u32, x: OpsBuf, pay: OpsBuf, sc: OpsBuf, out: OpsBuf, count: usize, rows: usize, cols: usize, add: bool) {
        let op = match bits { 3 => OP_N2_NF3_GEMV, 5 => OP_N2_NF5_GEMV, _ => OP_N2_NF4_GEMV };
        let mut c = Self::blank(op);
        c.b[0] = x; c.b[1] = pay; c.b[2] = sc; c.b[3] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: rows as u32, cols: cols as u32, aux1: u32::from(add), ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_nf4_gemv_draft(&mut self, x: OpsBuf, pay: OpsBuf, sc: OpsBuf, out: OpsBuf, count: usize, rows: usize, cols: usize, add: bool) {
        let mut c = Self::blank(OP_N2_NF4_GEMV);
        c.b[0] = x; c.b[1] = pay; c.b[2] = sc; c.b[3] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: rows as u32, cols: cols as u32, aux1: u32::from(add), aux2: 1, ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_draft_tap_mix(&mut self, t0: OpsBuf, t1: OpsBuf, t2: OpsBuf, t3: OpsBuf, mix: OpsBuf, norms: OpsBuf, out: OpsBuf, count: usize, hidden: usize, eps: f32) {
        let mut c = Self::blank(OP_N2_DRAFT_TAP_MIX);
        c.b[0] = t0; c.b[1] = t1; c.b[2] = t2; c.b[3] = t3; c.b[4] = mix; c.b[5] = norms; c.b[6] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: hidden as u32, f0: eps, ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_trellis_gemv(&mut self, x: OpsBuf, pay: OpsBuf, alpha: OpsBuf, lut: OpsBuf, out: OpsBuf, count: usize, rows: usize, cols: usize, rate: u32, add: bool) {
        let mut c = Self::blank(OP_N2_TRELLIS_GEMV);
        c.b[0] = x; c.b[1] = pay; c.b[2] = alpha; c.b[3] = lut; c.b[4] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: rows as u32, cols: cols as u32, aux0: rate, aux1: u32::from(add), ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_moe_trellis_gu_act(&mut self, x_rot: OpsBuf, top_ids: OpsBuf, gu_pay: OpsBuf, gu_al: OpsBuf, meta: OpsBuf, lut: OpsBuf, mid: OpsBuf, count: usize, top_k: usize, inter: usize, hidden: usize, gate_cap: f32, up_cap: f32) {
        let mut c = Self::blank(OP_N2_MOE_TRELLIS_GU_ACT);
        c.b[0] = x_rot; c.b[1] = top_ids; c.b[2] = gu_pay; c.b[3] = gu_al; c.b[4] = meta; c.b[5] = lut; c.b[6] = mid;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: inter as u32, cols: hidden as u32, aux0: top_k as u32, f0: gate_cap, f1: up_cap, ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_moe_trellis_dn_acc(&mut self, mid_rot: OpsBuf, top_ids: OpsBuf, top_wts: OpsBuf, dn_pay: OpsBuf, dn_al: OpsBuf, meta: OpsBuf, lut: OpsBuf, out: OpsBuf, count: usize, top_k: usize, hidden: usize, inter: usize) {
        let mut c = Self::blank(OP_N2_MOE_TRELLIS_DN_ACC);
        c.b[0] = mid_rot; c.b[1] = top_ids; c.b[2] = top_wts; c.b[3] = dn_pay; c.b[4] = dn_al; c.b[5] = meta; c.b[6] = lut; c.b[7] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: hidden as u32, cols: inter as u32, aux0: top_k as u32, ..Default::default() },
        };
        self.cmds.push(c);
    }

    /// Fused MoE Trellis Down + deterministic reduce + static k=4 mlp_sconv + optional resid/conv_hist (#3).
    #[allow(clippy::too_many_arguments)]
    pub fn n2_moe_trellis_dn_acc_sconv(
        &mut self,
        mid_rot: OpsBuf, top_ids: OpsBuf, top_wts: OpsBuf,
        dn_pay: OpsBuf, dn_al: OpsBuf, meta: OpsBuf, lut: OpsBuf,
        conv_w: OpsBuf, conv_state: OpsBuf, resid: Option<OpsBuf>, conv_hist: Option<OpsBuf>,
        out: OpsBuf,
        count: usize, top_k: usize, hidden: usize, inter: usize, inv_scale: f32,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.push(conv_w);
        self.extra_bufs.push(conv_state);
        self.extra_bufs.push(resid.unwrap_or(OpsBuf::NULL));
        self.extra_bufs.push(conv_hist.unwrap_or(OpsBuf::NULL));
        let mut c = Self::blank(OP_N2_MOE_TRELLIS_DN_ACC);
        c.flags = 1;
        c.bytes = bstart as u64;
        c.b[0] = mid_rot; c.b[1] = top_ids; c.b[2] = top_wts; c.b[3] = dn_pay; c.b[4] = dn_al; c.b[5] = meta; c.b[6] = lut; c.b[7] = out;
        let flags = u32::from(conv_hist.is_some()) | (u32::from(resid.is_some()) << 1);
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: hidden as u32, cols: inter as u32, aux0: top_k as u32, aux1: flags, f0: inv_scale, ..Default::default() },
        };
        self.cmds.push(c);
    }

    /// Fused RMSNorm + optional unrotated norm write + FWHT + Q rotation (#2).
    #[allow(clippy::too_many_arguments)]
    pub fn n2_rms_rot_q(
        &mut self,
        x: OpsBuf, gamma: OpsBuf, sg: OpsBuf, qmat: OpsBuf,
        out_rot: OpsBuf, out_norm: Option<OpsBuf>,
        count: usize, qdim: usize, hdim: usize, eps: f32,
    ) {
        let mut c = Self::blank(OP_N2_RMS_ROT_Q);
        c.b[0] = x; c.b[1] = gamma; c.b[2] = sg; c.b[3] = qmat; c.b[4] = out_rot;
        c.b[5] = out_norm.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: hdim as u32, cols: qdim as u32, aux0: u32::from(out_norm.is_some()), f0: eps, ..Default::default() },
        };
        self.cmds.push(c);
    }

    /// Persistent FEAG3M01 draft greedy argmax + optional top-1 softmax prob (#1).
    #[allow(clippy::too_many_arguments)]
    pub fn n2_draft_argmax(
        &mut self,
        logits: OpsBuf, vocab_ids: OpsBuf, out_toks: OpsBuf, out_probs: Option<OpsBuf>,
        n_draft_vocab: usize, step: usize,
    ) {
        let mut c = Self::blank(OP_N2_DRAFT_ARGMAX);
        c.b[0] = logits; c.b[1] = vocab_ids; c.b[2] = out_toks;
        c.b[3] = out_probs.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion {
            n2: OpsN2Params { cols: n_draft_vocab as u32, aux0: step as u32, aux1: u32::from(out_probs.is_some()), ..Default::default() },
        };
        self.cmds.push(c);
    }

    /// Persistent FEAG3M01 GPU embedding lookup (Tiers 0/1/3 + unrot) + fused rms_norm + step_bias + rec_cur (#1).
    #[allow(clippy::too_many_arguments)]
    pub fn n2_draft_embed_norm(
        &mut self,
        tok_buf: OpsBuf, tier_of_tok: OpsBuf, row_of_tok: OpsBuf,
        q4_q: OpsBuf, q4_sc: OpsBuf, q3_q: OpsBuf, q3_sc: OpsBuf, t0_w: OpsBuf,
        embed_sg: OpsBuf, embed_q: OpsBuf, embed_norm: OpsBuf, step_bias: OpsBuf,
        rec_cur: OpsBuf, h_cur: OpsBuf,
        hidden: usize, step: usize, immediate_tok: u32, use_immediate: bool, eps: f32,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.push(rec_cur);
        self.extra_bufs.push(h_cur);
        let mut c = Self::blank(OP_N2_DRAFT_EMBED_NORM);
        c.bytes = bstart as u64;
        c.b = [tok_buf, tier_of_tok, row_of_tok, q4_q, q4_sc, q3_q, q3_sc, t0_w, embed_sg, embed_q, embed_norm, step_bias];
        c.p = OpsParamsUnion {
            n2: OpsN2Params {
                rows: hidden as u32,
                aux0: step as u32,
                aux1: immediate_tok,
                aux2: u32::from(use_immediate),
                f0: eps,
                ..Default::default()
            },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_dense_f16_gemv(&mut self, x: OpsBuf, w_f16: OpsBuf, out: OpsBuf, count: usize, rows: usize, cols: usize, add: bool) {
        let mut c = Self::blank(OP_N2_DENSE_F16_GEMV);
        c.b[0] = x; c.b[1] = w_f16; c.b[2] = out;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { count: count as u32, rows: rows as u32, cols: cols as u32, aux1: u32::from(add), ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_head_scatter_greedy(&mut self, logits_sorted: OpsBuf, inv_perm: OpsBuf, logits_out: OpsBuf, win_ids: OpsBuf, win_vals: OpsBuf, unpadded_vocab: usize, softcap: f32) {
        let mut c = Self::blank(OP_N2_HEAD_SCATTER_GREEDY);
        c.b[0] = logits_sorted; c.b[1] = inv_perm; c.b[2] = logits_out; c.b[3] = win_ids; c.b[4] = win_vals;
        c.p = OpsParamsUnion {
            n2: OpsN2Params { rows: unpadded_vocab as u32, cols: unpadded_vocab as u32, f0: softcap, ..Default::default() },
        };
        self.cmds.push(c);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn n2_head_scatter_greedy_multi(&mut self, t1: OpsBuf, t2: OpsBuf, t3: OpsBuf, t0: OpsBuf, inv_perm: OpsBuf, win_ids: OpsBuf, win_vals: OpsBuf, count: usize, n4: usize, n3: usize, nt: usize, unpadded_vocab: usize, softcap: f32) {
        let n_tiles = unpadded_vocab.div_ceil(512);
        let mut c = Self::blank(OP_N2_HEAD_SCATTER_GREEDY_MULTI);
        c.b[0] = t1; c.b[1] = t2; c.b[2] = t3; c.b[3] = t0; c.b[4] = inv_perm; c.b[5] = win_ids; c.b[6] = win_vals;
        c.p = OpsParamsUnion {
            n2: OpsN2Params {
                count: count as u32,
                rows: n_tiles as u32,
                cols: unpadded_vocab as u32,
                aux0: n4 as u32,
                aux1: n3 as u32,
                aux2: nt as u32,
                f0: softcap,
                ..Default::default()
            },
        };
        self.cmds.push(c);
    }

    /// Compact accepted speculative tree KV slots in-place: `slot(base_pos + path[j]) -> slot(base_pos + j)`.
    pub fn tree_accept_kv(
        &mut self,
        k_cache: OpsBuf,
        v_cache: OpsBuf,
        k_scales: Option<OpsBuf>,
        v_scales: Option<OpsBuf>,
        params: OpsTreeKvParams,
    ) {
        let mut c = Self::blank(OP_TREE_ACCEPT_KV);
        c.b[0] = k_cache;
        c.b[1] = v_cache;
        c.b[2] = k_scales.unwrap_or(OpsBuf::NULL);
        c.b[3] = v_scales.unwrap_or(OpsBuf::NULL);
        c.p = OpsParamsUnion { tree_kv: params };
        self.cmds.push(c);
    }

    /// Batched LM Head for M = 1..=8 tokens (reads 260 MB weights ONCE!):
    /// `write_f16 == false`: fused greedy argmax per token (`win_ids[M, tiles]`, `win_vals[M, tiles]`).
    /// `write_f16 == true`: writes FP16 `logits_f16[M, unpadded_vocab]` for DSpark Markov refinement.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_batch(
        &mut self,
        proj: NativeProjection,
        x_f32: OpsBuf,
        x_h: OpsBuf,
        x_sum: OpsBuf,
        win_ids: Option<OpsBuf>,
        win_vals: Option<OpsBuf>,
        logits_f16: Option<OpsBuf>,
        logits_fallback: OpsBuf,
        count: usize,
        cols: usize,
        vocab: usize,
        unpadded_vocab: usize,
        write_f16: bool,
        softcap: f32,
        n_tiles_stride: usize,
    ) {
        let mut c = Self::blank(OP_LM_HEAD_BATCH);
        c.proj = proj;
        c.b[0] = x_f32;
        c.b[1] = x_h;
        c.b[2] = x_sum;
        c.b[3] = win_ids.unwrap_or(OpsBuf::NULL);
        c.b[4] = win_vals.unwrap_or(OpsBuf::NULL);
        c.b[5] = logits_f16.unwrap_or(OpsBuf::NULL);
        c.b[6] = logits_fallback;
        c.p = OpsParamsUnion {
            batch_head: OpsBatchHeadParams {
                count: count as u32,
                cols: cols as u32,
                vocab: vocab as u32,
                unpadded_vocab: unpadded_vocab as u32,
                write_f16: u32::from(write_f16),
                softcap,
                n_tiles: n_tiles_stride as u32,
                pad0: 0,
            },
        };
        self.cmds.push(c);
    }

    /// One sequential DSpark `rnn_hidden` Markov step + folded INT8 head bias + GPU argmax -> `tok_seq[step+1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_step(
        &mut self,
        state_in: OpsBuf,
        tok_seq: OpsBuf,
        markov_w1: OpsBuf,
        draft_h: OpsBuf,
        f_rnn: OpsBuf,
        rnn_w: OpsBuf,
        rnn_b: OpsBuf,
        state_out: OpsBuf,
        latent_out: OpsBuf,
        base_logits_f16: OpsBuf,
        fold_w_i8: OpsBuf,
        fold_scale: OpsBuf,
        fold_bias: OpsBuf,
        win_ids: OpsBuf,
        win_vals: OpsBuf,
        step: usize,
        rank: usize,
        hidden: usize,
        unpadded_vocab: usize,
        softcap: f32,
    ) {
        let bstart = self.extra_bufs.len();
        self.extra_bufs.push(base_logits_f16);
        self.extra_bufs.push(fold_w_i8);
        self.extra_bufs.push(fold_scale);
        self.extra_bufs.push(fold_bias);
        self.extra_bufs.push(win_ids);
        self.extra_bufs.push(win_vals);
        let mut c = Self::blank(OP_DSPARK_STEP);
        c.bytes = bstart as u64;
        c.b[0] = state_in;
        c.b[1] = tok_seq;
        c.b[2] = markov_w1;
        c.b[3] = draft_h;
        c.b[4] = f_rnn;
        c.b[5] = rnn_w;
        c.b[6] = rnn_b;
        c.b[7] = state_out;
        c.b[8] = latent_out;
        c.p = OpsParamsUnion {
            dspark: OpsDsparkStepParams {
                step: step as u32,
                rank: rank as u32,
                hidden: hidden as u32,
                unpadded_vocab: unpadded_vocab as u32,
                n_tiles: unpadded_vocab.div_ceil(512) as u32,
                softcap,
                pad0: 0,
                pad1: 0,
            },
        };
        self.cmds.push(c);
    }

    /// Execute the recorded tape inside ONE Metal command buffer (1 GPU wait total).
    pub fn execute(&self, gpu: &Linear, slabs: &[*mut c_void]) -> Result<(), String> {
        if self.cmds.is_empty() {
            return Ok(());
        }
        let mut err = [0u8; 512];
        let ok = unsafe {
            emlx_ops_execute(
                gpu.handle_ptr(),
                self.cmds.as_ptr(),
                self.cmds.len(),
                if self.extra_projs.is_empty() { ptr::null() } else { self.extra_projs.as_ptr() },
                self.extra_projs.len(),
                if self.extra_bufs.is_empty() { ptr::null() } else { self.extra_bufs.as_ptr() },
                self.extra_bufs.len(),
                if slabs.is_empty() { ptr::null() } else { slabs.as_ptr() },
                slabs.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if ok {
            Ok(())
        } else {
            let end = err.iter().position(|&b| b == 0).unwrap_or(err.len());
            let msg = CStr::from_bytes_with_nul(&err[..=end.min(err.len() - 1)])
                .ok()
                .and_then(|s| s.to_str().ok())
                .unwrap_or("Metal ops execution failed");
            Err(msg.to_owned())
        }
    }
}

/// Partition `(token * top_k + slot)` assignments into contiguous buckets of at most 8 tokens
/// per expert so `ops_moe_grouped_*` reads each expert's weights once across up to 8 tokens.
pub(crate) fn build_moe_buckets(
    top_ids: &[u32],
    n_experts: usize,
    sorted_slots: &mut Vec<u32>,
    buckets: &mut Vec<OpsMoeBucket>,
) {
    sorted_slots.clear();
    buckets.clear();
    let total = top_ids.len();
    if total == 0 || n_experts == 0 {
        return;
    }
    let mut counts = vec![0u32; n_experts];
    for &eid in top_ids {
        let e = eid as usize;
        if e < n_experts {
            counts[e] += 1;
        }
    }
    let mut offsets = vec![0u32; n_experts];
    let mut acc = 0u32;
    for e in 0..n_experts {
        offsets[e] = acc;
        acc += counts[e];
    }
    sorted_slots.resize(acc as usize, 0);
    let mut curs = offsets.clone();
    for (slot, &eid) in top_ids.iter().enumerate() {
        let e = eid as usize;
        if e < n_experts {
            let pos = curs[e] as usize;
            sorted_slots[pos] = slot as u32;
            curs[e] += 1;
        }
    }
    for e in 0..n_experts {
        let mut rem = counts[e];
        let mut st = offsets[e];
        while rem > 0 {
            let take = rem.min(8);
            buckets.push(OpsMoeBucket {
                expert_id: e as u32,
                start: st,
                len: take,
                pad: 0,
            });
            st += take;
            rem -= take;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{QuantFormat, QuantMatrix};

    fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let u = (s as f32) / (u32::MAX as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn temperature_metal_global_attention_matches_fp64() {
        let gpu = Linear::new().unwrap();
        let hd = 32usize;
        let n = 3usize;
        // Two groups of identical keys give a closed-form FP64 softmax.
        let run = |start: usize, sliding: usize, temp: crate::AttentionTemperature| {
            let len = start + n;
            let q = upload_f32(&gpu, &vec![1.; hd * n]);
            let mut k = OpsBuffer::new(&gpu, len * hd * 2, true).unwrap();
            let mut v = OpsBuffer::new(&gpu, len * hd * 2, true).unwrap();
            let out = OpsBuffer::new(&gpu, n * hd * 4, true).unwrap();
            let keys = k.as_mut_slice::<half::f16>(len * hd);
            let values = v.as_mut_slice::<half::f16>(len * hd);
            for t in 0..len {
                let active = t % 2 == 0;
                keys[t * hd..][..hd].fill(half::f16::from_f32(if active { 0.25 } else { 0. }));
                values[t * hd..][..hd].fill(half::f16::from_f32(if active { 1. } else { 0. }));
            }
            let mut tape = OpsTape::with_temperature(temp);
            tape.attn_flash(
                q.as_buf(),
                k.as_buf(),
                v.as_buf(),
                None,
                None,
                None,
                None,
                None,
                None,
                out.as_buf(),
                None,
                None,
                OpsAttnParams {
                    count: n as u32,
                    base_pos: start as u32,
                    nq: 1,
                    nk: 1,
                    head_dim: hd as u32,
                    kv_cap: len as u32,
                    sliding: sliding as u32,
                    d_rel: 0,
                    rel_extent: 0,
                    has_sink: 0,
                    has_gate: 0,
                    kv_int8: 0,
                    scale: (hd as f32).sqrt().recip(),
                    splits: 1,
                    k_clip_thresh: 0.,
                    v_norm_eps: 0.,
                },
            );
            tape.execute(&gpu, &[]).unwrap();
            out.as_slice::<f32>(n * hd).to_vec()
        };
        let auto = crate::AttentionTemperature { gain: 1., auto: true };
        let off = Default::default();
        assert_eq!(run(30, 0, off), run(30, 0, auto));
        assert_eq!(run(30, 16, off), run(30, 16, crate::AttentionTemperature { gain: 1.75, auto: true }));
        let mut worst = 0f64;
        for start in [16383, 32768] {
            let rows = run(start, 0, auto);
            for (i, row) in rows.chunks_exact(hd).enumerate() {
                let pos = start + i;
                let gain = (pos as f64).ln().max(16384f64.ln()) / 16384f64.ln();
                let a = (pos / 2 + 1) as f64 * (gain * 0.25 * (hd as f64).sqrt()).exp();
                let expected = a / (a + pos.div_ceil(2) as f64);
                for &x in row {
                    assert!(x.is_finite());
                    worst = worst.max((f64::from(x) - expected).abs());
                }
            }
        }
        eprintln!("Metal auto attention vs FP64 max abs={worst:e}");
        assert!(worst < 5e-4);
    }

    fn upload_f32(gpu: &Linear, data: &[f32]) -> OpsBuffer {
        let mut buf = OpsBuffer::new(gpu, data.len() * 4, true).expect("alloc");
        buf.as_mut_slice::<f32>(data.len()).copy_from_slice(data);
        buf
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn ops_norm_l2clip_convs_attnres_messages_parity() {
        let gpu = Linear::new().expect("Metal device");
        let count = 4usize;
        let dim = 64usize;

        // 1) RMSNorm with residual + gamma
        let x_data = det_vec(count * dim, 1, 1.5);
        let r_data = det_vec(count * dim, 2, 1.2);
        let g_data = det_vec(dim, 3, 0.8);
        let x_b = upload_f32(&gpu, &x_data);
        let r_b = upload_f32(&gpu, &r_data);
        let g_b = upload_f32(&gpu, &g_data);
        let o_b = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();

        let mut tape = OpsTape::default();
        tape.rms_norm(x_b.as_buf(), Some(r_b.as_buf()), Some(g_b.as_buf()), o_b.as_buf(), count, dim, 1e-6, 0.0);
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_r = r_data.clone();
        let mut ref_o = vec![0.0f32; count * dim];
        for t in 0..count {
            let mut sq = 0.0f32;
            for d in 0..dim {
                ref_r[t * dim + d] += x_data[t * dim + d];
                sq += ref_r[t * dim + d] * ref_r[t * dim + d];
            }
            let inv = (sq / dim as f32 + 1e-6).sqrt().recip();
            for d in 0..dim {
                ref_o[t * dim + d] = ref_r[t * dim + d] * inv * g_data[d];
            }
        }
        assert!(max_abs_diff(r_b.as_slice::<f32>(count * dim), &ref_r) < 1e-5);
        assert!(max_abs_diff(o_b.as_slice::<f32>(count * dim), &ref_o) < 1e-5);

        // 2) L2 clip + scale + global log scaling
        let n_heads = 4usize;
        let hd = 32usize;
        let q_data = det_vec(count * n_heads * hd, 4, 8.0);
        let s_data = det_vec(n_heads * hd, 5, 1.2);
        let q_b = upload_f32(&gpu, &q_data);
        let s_b = upload_f32(&gpu, &s_data);
        let base_pos = 10_000usize;
        let thresh = 10.0f32;
        let log_floor = 8192.0f32;
        let log_alpha = 0.1f32;

        tape.clear();
        tape.l2_clip_scale(
            q_b.as_buf(), Some(s_b.as_buf()), count, n_heads, hd,
            base_pos, thresh, 1e-6, log_floor, log_alpha,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_q = q_data.clone();
        for t in 0..count {
            let ratio = ((base_pos + t + 1) as f32) / log_floor;
            let lmul = if ratio > 1.0 { 1.0 + log_alpha * ratio.ln() } else { 1.0 };
            for h in 0..n_heads {
                let off = (t * n_heads + h) * hd;
                let mut sq = 0.0f32;
                for d in 0..hd {
                    let v = ref_q[off + d] * s_data[h * hd + d];
                    ref_q[off + d] = v;
                    sq += v * v;
                }
                let mult = (thresh / (sq.sqrt() + 1e-6)).min(1.0) * lmul;
                for d in 0..hd {
                    ref_q[off + d] *= mult;
                }
            }
        }
        assert!(max_abs_diff(q_b.as_slice::<f32>(q_data.len()), &ref_q) < 1e-4);

        // 3) Static ShortConv + Dynamic ShortConv (verifying exact tap order & rolling state!)
        let ch = 32usize;
        let cx = det_vec(count * ch, 6, 1.0);
        let cw = det_vec(ch * 4, 7, 0.5);
        let cres = det_vec(count * ch, 8, 0.7);
        let cst_init = det_vec(3 * ch, 9, 0.6);
        let cx_b = upload_f32(&gpu, &cx);
        let cw_b = upload_f32(&gpu, &cw);
        let cres_b = upload_f32(&gpu, &cres);
        let cst_b = upload_f32(&gpu, &cst_init);
        let cout_b = OpsBuffer::new(&gpu, count * ch * 4, true).unwrap();

        let inv_s5 = 5.0f32.sqrt().recip();
        tape.clear();
        tape.short_conv(
            cx_b.as_buf(), cw_b.as_buf(), cst_b.as_buf(), Some(cres_b.as_buf()),
            cout_b.as_buf(), count, ch, inv_s5,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_st = cst_init.clone();
        let mut ref_co = vec![0.0f32; count * ch];
        for c in 0..ch {
            let (mut s0, mut s1, mut s2) = (ref_st[c], ref_st[ch + c], ref_st[2 * ch + c]);
            for t in 0..count {
                let xt = cx[t * ch + c];
                let y = (cw[c * 4] * s0 + cw[c * 4 + 1] * s1 + cw[c * 4 + 2] * s2 + cw[c * 4 + 3] * xt + xt) * inv_s5 + cres[t * ch + c];
                ref_co[t * ch + c] = y;
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
            ref_st[c] = s0;
            ref_st[ch + c] = s1;
            ref_st[2 * ch + c] = s2;
        }
        assert!(max_abs_diff(cout_b.as_slice::<f32>(count * ch), &ref_co) < 1e-5);
        assert!(max_abs_diff(cst_b.as_slice::<f32>(3 * ch), &ref_st) < 1e-5);

        // Dynamic ShortConv: lag 0 -> x[t], lag 1 -> s2 (t-1), lag 2 -> s1 (t-2), lag 3 -> s0 (t-3), scale 1/3
        let dh = 4usize;
        let dsw = det_vec(4 * ch, 10, 0.4);
        let ddw = det_vec(count * dh * 4, 11, 0.3);
        let dst_b = upload_f32(&gpu, &cst_init);
        let dsw_b = upload_f32(&gpu, &dsw);
        let ddw_b = upload_f32(&gpu, &ddw);
        let dout_b = OpsBuffer::new(&gpu, count * ch * 4, true).unwrap();
        tape.clear();
        tape.dyn_short_conv(
            cx_b.as_buf(), dsw_b.as_buf(), ddw_b.as_buf(), dst_b.as_buf(),
            dout_b.as_buf(), count, ch, dh, 1.0 / 3.0,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_do = vec![0.0f32; count * ch];
        let mut ref_dst = cst_init.clone();
        for c in 0..ch {
            let h = c / (ch / dh);
            let (mut s0, mut s1, mut s2) = (ref_dst[c], ref_dst[ch + c], ref_dst[2 * ch + c]);
            for t in 0..count {
                let xt = cx[t * ch + c];
                let db = (t * dh + h) * 4;
                let y = (xt * (dsw[c] + ddw[db])
                    + s2 * (dsw[ch + c] + ddw[db + 1])
                    + s1 * (dsw[2 * ch + c] + ddw[db + 2])
                    + s0 * (dsw[3 * ch + c] + ddw[db + 3])
                    + xt) / 3.0;
                ref_do[t * ch + c] = y;
                s0 = s1;
                s1 = s2;
                s2 = xt;
            }
            ref_dst[c] = s0;
            ref_dst[ch + c] = s1;
            ref_dst[2 * ch + c] = s2;
        }
        assert!(max_abs_diff(dout_b.as_slice::<f32>(count * ch), &ref_do) < 1e-5);
        assert!(max_abs_diff(dst_b.as_slice::<f32>(3 * ch), &ref_dst) < 1e-5);

        // 4) Block AttentionResidual (n_blocks=3, has_partial=true, n_queries=3, normalize_values=true)
        let n_blocks = 3usize;
        let nq_res = 3usize;
        let blks_data = det_vec(n_blocks * count * dim, 12, 1.3);
        let part_data = det_vec(count * dim, 13, 1.1);
        let qr_data = det_vec(nq_res * dim, 14, 0.7);
        let blks_b = upload_f32(&gpu, &blks_data);
        let part_b = upload_f32(&gpu, &part_data);
        let qr_b = upload_f32(&gpu, &qr_data);
        let res_o = OpsBuffer::new(&gpu, nq_res * count * dim * 4, true).unwrap();

        tape.clear();
        tape.attn_residual(
            blks_b.as_buf(), Some(part_b.as_buf()), qr_b.as_buf(), res_o.as_buf(),
            count, dim, n_blocks, nq_res, true, false, 1e-6,
        );
        tape.execute(&gpu, &[]).unwrap();

        let mut ref_ar = vec![0.0f32; nq_res * count * dim];
        let total_s = n_blocks + 1;
        let sc = (dim as f32).sqrt().recip();
        for t in 0..count {
            let mut states = Vec::with_capacity(total_s);
            for b in 0..n_blocks {
                let off = (b * count + t) * dim;
                states.push(&blks_data[off..off + dim]);
            }
            states.push(&part_data[t * dim..(t + 1) * dim]);
            let invs: Vec<f32> = states.iter().map(|st| {
                let sq: f32 = st.iter().map(|v| v * v).sum();
                (sq / dim as f32 + 1e-6).sqrt().recip()
            }).collect();
            for q in 0..nq_res {
                let qv = &qr_data[q * dim..(q + 1) * dim];
                let logits: Vec<f32> = (0..total_s).map(|s| {
                    let dot: f32 = qv.iter().zip(states[s].iter()).map(|(a, b)| a * b).sum();
                    dot * invs[s] * sc
                }).collect();
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let out_off = (q * count + t) * dim;
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for s in 0..total_s {
                        acc += (exps[s] / sum) * (states[s][d] * invs[s]);
                    }
                    ref_ar[out_off + d] = acc;
                }
            }
        }
        assert!(max_abs_diff(res_o.as_slice::<f32>(ref_ar.len()), &ref_ar) < 1e-5);

        // 5) Message pair norm + message gate apply
        let m_data = det_vec(count * dim, 15, 0.9);
        let f_data = det_vec(count * dim, 16, 0.5);
        let g2_data = det_vec(count * dim, 17, 0.5);
        let m_b = upload_f32(&gpu, &m_data);
        let f_b = upload_f32(&gpu, &f_data);
        let g2_b = upload_f32(&gpu, &g2_data);
        let pair_b = OpsBuffer::new(&gpu, count * 2 * dim * 4, true).unwrap();
        let mg_o = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();

        tape.clear();
        tape.message_pair_norm(x_b.as_buf(), m_b.as_buf(), pair_b.as_buf(), count, dim, 1e-6);
        tape.message_gate_apply(x_b.as_buf(), m_b.as_buf(), f_b.as_buf(), g2_b.as_buf(), mg_o.as_buf(), count * dim);
        tape.execute(&gpu, &[]).unwrap();

        let ref_mg: Vec<f32> = (0..count * dim)
            .map(|i| (1.0 - f_data[i].tanh()) * x_data[i] + g2_data[i].tanh() * m_data[i])
            .collect();
        assert!(max_abs_diff(mg_o.as_slice::<f32>(count * dim), &ref_mg) < 1e-5);
    }

    #[test]
    fn ops_attn_fp16_and_int8_split_decode_parity() {
        let gpu = Linear::new().expect("Metal device");
        let nq = 4usize;
        let nk = 2usize;
        let hd = 64usize;
        let d_rel = 16usize;
        let rel_extent = 64usize;
        let total_len = 160usize; // > 128 so split-K decode triggers!

        let q_all = det_vec(total_len * nq * hd, 21, 0.6);
        let k_all = det_vec(total_len * nk * hd, 22, 0.6);
        let v_all = det_vec(total_len * nk * hd, 23, 0.6);
        let rq_all = det_vec(total_len * nq * d_rel, 24, 0.4);
        let rel_proj = det_vec(d_rel * rel_extent, 25, 0.3);
        let sinks = det_vec(total_len * nq, 26, 0.5);
        let gates = det_vec(total_len * nq * hd, 27, 0.7);

        let k_b = upload_f32(&gpu, &k_all);
        let v_b = upload_f32(&gpu, &v_all);
        let q_last = upload_f32(&gpu, &q_all[(total_len - 1) * nq * hd..]);
        let rq_last = upload_f32(&gpu, &rq_all[(total_len - 1) * nq * d_rel..]);
        let rp_b = upload_f32(&gpu, &rel_proj);
        let sk_last = upload_f32(&gpu, &sinks[(total_len - 1) * nq..]);
        let gt_last = upload_f32(&gpu, &gates[(total_len - 1) * nq * hd..]);

        // CPU exact reference at position total_len - 1
        let qpos = total_len - 1;
        let scale = (hd as f32).sqrt().recip();
        let mut ref_out = vec![0.0f32; nq * hd];
        for h in 0..nq {
            let kh = h / (nq / nk);
            let qv = &q_all[(qpos * nq + h) * hd..((qpos * nq + h + 1) * hd)];
            let rqv = &rq_all[(qpos * nq + h) * d_rel..((qpos * nq + h + 1) * d_rel)];
            let sink_v = sinks[qpos * nq + h];
            let mut scores = Vec::with_capacity(total_len);
            let mut mx = sink_v;
            for kp in 0..total_len {
                let kv = &k_all[(kp * nk + kh) * hd..((kp * nk + kh + 1) * hd)];
                let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                let dist = qpos - kp;
                if dist < rel_extent {
                    for r in 0..d_rel {
                        s += rqv[r] * rel_proj[r * rel_extent + dist];
                    }
                }
                mx = mx.max(s);
                scores.push(s);
            }
            let mut denom = (sink_v - mx).exp();
            let mut acc = vec![0.0f32; hd];
            for (kp, &s) in scores.iter().enumerate() {
                let w = (s - mx).exp();
                denom += w;
                let vv = &v_all[(kp * nk + kh) * hd..((kp * nk + kh + 1) * hd)];
                for d in 0..hd {
                    acc[d] += w * vv[d];
                }
            }
            for d in 0..hd {
                let g = gates[(qpos * nq + h) * hd + d];
                let sig = 1.0 / (1.0 + (-g).exp());
                ref_out[h * hd + d] = (acc[d] / denom) * sig;
            }
        }

        // Test FP16 KV, INT8 KV, INT4 Q4_G32 KV, Turbo3 (3), Polar3 (4), and QJL2 (5)!
        for &kv_int8 in &[0u32, 1u32, 2u32, 3u32, 4u32, 5u32] {
            let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = match kv_int8 {
                5 => (nk * (hd / 32) * 12, nk * (hd / 32) * 8, nk * 4, nk * 2),
                3 | 4 => (nk * (hd / 32) * 12, nk * (hd / 32) * 12, nk * 2, nk * 2),
                2 => (nk * (hd / 2), nk * (hd / 2), nk * (hd / 32) * 4, nk * (hd / 32) * 4),
                1 => (nk * hd, nk * hd, nk * 2, nk * 2),
                _ => (nk * hd * 2, nk * hd * 2, nk * 2, nk * 2),
            };
            let kc = OpsBuffer::new(&gpu, total_len * k_slot_kv, false).unwrap();
            let vc = OpsBuffer::new(&gpu, total_len * v_slot_kv, false).unwrap();
            let ks = OpsBuffer::new(&gpu, total_len * k_slot_sc, false).unwrap();
            let vs = OpsBuffer::new(&gpu, total_len * v_slot_sc, false).unwrap();
            let out_b = OpsBuffer::new(&gpu, nq * hd * 4, true).unwrap();
            let splits = 8u32;
            let pml = OpsBuffer::new(&gpu, (nq * splits as usize) * 8, false).unwrap();
            let po = OpsBuffer::new(&gpu, (nq * splits as usize * hd) * 4, false).unwrap();

            let mut tape = OpsTape::default();
            tape.kv_write(
                k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(),
                Some(ks.as_buf()), Some(vs.as_buf()),
                OpsAttnParams {
                    count: total_len as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
                    head_dim: hd as u32, kv_cap: total_len as u32, sliding: 0,
                    d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                    has_sink: 1, has_gate: 1, kv_int8, scale, splits,
                    k_clip_thresh: 0.0, v_norm_eps: 0.0,
                },
            );
            tape.attn_flash(
                q_last.as_buf(), kc.as_buf(), vc.as_buf(), Some(ks.as_buf()), Some(vs.as_buf()),
                Some(rq_last.as_buf()), Some(rp_b.as_buf()), Some(sk_last.as_buf()), Some(gt_last.as_buf()),
                out_b.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                OpsAttnParams {
                    count: 1, base_pos: qpos as u32, nq: nq as u32, nk: nk as u32,
                    head_dim: hd as u32, kv_cap: total_len as u32, sliding: 0,
                    d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                    has_sink: 1, has_gate: 1, kv_int8, scale, splits,
                    k_clip_thresh: 0.0, v_norm_eps: 0.0,
                },
            );
            tape.execute(&gpu, &[]).unwrap();
            let diff = max_abs_diff(out_b.as_slice::<f32>(nq * hd), &ref_out);
            let tol = match kv_int8 {
                0 => 2e-3,
                1 => 1.5e-2,
                2 => 8e-2,
                3 => 1.2e-1,
                4 => 1.4e-1,
                _ => 2.2e-1,
            };
            assert!(diff < tol, "kv_int8={kv_int8} diff={diff} exceeded tol={tol}");
        }
    }

    #[test]
    fn ops_moe_nvfp4_decode_and_grouped_parity() {
        let gpu = Linear::new().expect("Metal device");
        let n_experts = 6usize;
        let top_k = 2usize;
        let hidden = 128usize;
        let inter = 64usize; // non-multiple of 256 to exercise edge sizes too!
        let count = 5usize;

        let x_data = det_vec(count * hidden, 31, 0.8);
        let r_logits = det_vec(count * n_experts, 32, 1.5);
        let r_bias = det_vec(n_experts, 33, 0.3);

        // Quantize synthetic NVFP4 experts with nontrivial per-expert weight_scale_2
        let mut gate_bufs = Vec::new();
        let mut up_bufs = Vec::new();
        let mut down_bufs = Vec::new();
        let mut gate_deq = Vec::new();
        let mut up_deq = Vec::new();
        let mut down_deq = Vec::new();
        let mut planes_cpu = Vec::new();

        for e in 0..n_experts {
            let gw = det_vec(inter * hidden, 100 + e as u32 * 3, 0.5);
            let uw = det_vec(inter * hidden, 101 + e as u32 * 3, 0.5);
            let dw = det_vec(hidden * inter, 102 + e as u32 * 3, 0.5);
            let gq = QuantMatrix::from_f32(QuantFormat::NvFp4, inter, hidden, &gw).unwrap();
            let uq = QuantMatrix::from_f32(QuantFormat::NvFp4, inter, hidden, &uw).unwrap();
            let dq = QuantMatrix::from_f32(QuantFormat::NvFp4, hidden, inter, &dw).unwrap();
            let gs2 = 0.75 + 0.1 * e as f32;
            let us2 = 1.15 - 0.05 * e as f32;
            let ds2 = 0.9 + 0.08 * e as f32;

            gate_deq.push(gq.dequantize_f32().into_iter().map(|v| v * gs2).collect::<Vec<_>>());
            up_deq.push(uq.dequantize_f32().into_iter().map(|v| v * us2).collect::<Vec<_>>());
            down_deq.push(dq.dequantize_f32().into_iter().map(|v| v * ds2).collect::<Vec<_>>());

            let mut gb = OpsBuffer::new(&gpu, gq.as_bytes().len(), true).unwrap();
            gb.as_mut_slice::<u8>(gq.as_bytes().len()).copy_from_slice(gq.as_bytes());
            let mut ub = OpsBuffer::new(&gpu, uq.as_bytes().len(), true).unwrap();
            ub.as_mut_slice::<u8>(uq.as_bytes().len()).copy_from_slice(uq.as_bytes());
            let mut db = OpsBuffer::new(&gpu, dq.as_bytes().len(), true).unwrap();
            db.as_mut_slice::<u8>(dq.as_bytes().len()).copy_from_slice(dq.as_bytes());

            planes_cpu.push(OpsMoePlanePtr {
                gate_addr: gb.gpu_address(),
                up_addr: ub.gpu_address(),
                down_addr: db.gpu_address(),
                gate_scale2: gq.tensor_scale() * gs2,
                up_scale2: uq.tensor_scale() * us2,
                down_scale2: dq.tensor_scale() * ds2,
                pad: 0,
            });
            gate_bufs.push(gb);
            up_bufs.push(ub);
            down_bufs.push(db);
        }

        let mut slabs: Vec<*mut c_void> = Vec::new();
        for b in gate_bufs.iter().chain(up_bufs.iter()).chain(down_bufs.iter()) {
            slabs.push(b.raw());
        }

        let x_b = upload_f32(&gpu, &x_data);
        let rl_b = upload_f32(&gpu, &r_logits);
        let rb_b = upload_f32(&gpu, &r_bias);
        let ids_b = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
        let wts_b = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
        let mut pl_b = OpsBuffer::new(&gpu, planes_cpu.len() * std::mem::size_of::<OpsMoePlanePtr>(), true).unwrap();
        pl_b.as_mut_slice::<OpsMoePlanePtr>(planes_cpu.len()).copy_from_slice(&planes_cpu);
        let mid_b = OpsBuffer::new(&gpu, count * top_k * inter * 4, false).unwrap();
        let sout_b = OpsBuffer::new(&gpu, count * top_k * hidden * 4, false).unwrap();
        let out_dec = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
        let out_grp = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();

        let route_scale = 8.0f32;
        let gate_cap = 4.0f32;
        let up_cap = 25.0f32;
        let moe_p = OpsMoeParams {
            count: count as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
            fmt: 0, act_mode: 1, gate_cap, up_cap,
            n_experts: n_experts as u32, fixed_buckets: 0, tile_m: 0,
            fuse_flags: 0, norm_eps: 0.0, conv_inv_scale: 0.0, pad0: 0, pad1: 0,
        };

        // 1) Route + ungrouped decode MoE path (uses ops_moe_down_combine_par)
        let mut tape = OpsTape::default();
        tape.moe_route(
            rl_b.as_buf(), Some(rb_b.as_buf()), ids_b.as_buf(), wts_b.as_buf(),
            OpsRouteParams { count: count as u32, n_experts: n_experts as u32, top_k: top_k as u32, use_sigmoid: 1, has_bias: 1, route_scale, top_p: 1.0 },
        );
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), None, out_dec.as_buf(), None, None, None, 0, moe_p,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // 2) Grouped bucketed prefill MoE path (host buckets)
        let top_ids = ids_b.as_slice::<u32>(count * top_k);
        let top_wts = wts_b.as_slice::<f32>(count * top_k);
        let mut sorted = Vec::new();
        let mut buckets = Vec::new();
        build_moe_buckets(top_ids, n_experts, &mut sorted, &mut buckets);
        let mut ss_b = OpsBuffer::new(&gpu, sorted.len() * 8, true).unwrap();
        ss_b.as_mut_slice::<u32>(sorted.len()).copy_from_slice(&sorted);
        let mut bk_b = OpsBuffer::new(&gpu, (count * top_k).max(buckets.len()) * std::mem::size_of::<OpsMoeBucket>(), true).unwrap();
        bk_b.as_mut_slice::<OpsMoeBucket>(buckets.len()).copy_from_slice(&buckets);

        let mut moe_p_host = moe_p;
        moe_p_host.fixed_buckets = buckets.len() as u32;
        tape.clear();
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), Some(sout_b.as_buf()), out_grp.as_buf(),
            Some(ss_b.as_buf()), Some(bk_b.as_buf()), None, buckets.len(), moe_p_host,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // 3) GPU-built buckets path (single-CB resident prefill)
        let out_gpu_grp = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
        let meta_b = OpsBuffer::new(&gpu, 16, false).unwrap();
        let max_bkts = (n_experts + (count * top_k) / 8 + 1).min(count * top_k);
        tape.clear();
        tape.moe_run(
            x_b.as_buf(), ids_b.as_buf(), wts_b.as_buf(), pl_b.as_buf(),
            mid_b.as_buf(), Some(sout_b.as_buf()), out_gpu_grp.as_buf(),
            Some(ss_b.as_buf()), Some(bk_b.as_buf()), Some(meta_b.as_buf()), max_bkts, moe_p,
        );
        tape.execute(&gpu, &slabs).unwrap();

        // CPU reference
        let mut ref_out = vec![0.0f32; count * hidden];
        for t in 0..count {
            let xt = &x_data[t * hidden..(t + 1) * hidden];
            for k in 0..top_k {
                let e = top_ids[t * top_k + k] as usize;
                let wt = top_wts[t * top_k + k];
                let mut mid = vec![0.0f32; inter];
                for r in 0..inter {
                    let g: f32 = gate_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                    let u: f32 = up_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                    let sg = 1.0 / (1.0 + (-g).exp());
                    mid[r] = ((g / gate_cap).tanh() * gate_cap * sg) * ((u / up_cap).tanh() * up_cap);
                }
                for r in 0..hidden {
                    let d: f32 = down_deq[e][r * inter..(r + 1) * inter].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                    ref_out[t * hidden + r] += d * wt;
                }
            }
        }
        let d_dec = max_abs_diff(out_dec.as_slice::<f32>(count * hidden), &ref_out);
        let d_grp = max_abs_diff(out_grp.as_slice::<f32>(count * hidden), &ref_out);
        let d_gpu = max_abs_diff(out_gpu_grp.as_slice::<f32>(count * hidden), &ref_out);
        let d_dec_grp = max_abs_diff(out_dec.as_slice::<f32>(count * hidden), out_grp.as_slice::<f32>(count * hidden));
        // Both decode and grouped MoE paths use FP16 mid/slot_out (~1e-3 relative precision).
        let scale_ref = ref_out.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(d_dec < 2e-3 * scale_ref, "d_dec={d_dec} scale={scale_ref}");
        assert!(d_grp < 2e-3 * scale_ref, "d_grp={d_grp} scale={scale_ref}");
        assert!(d_gpu < 2e-3 * scale_ref, "d_gpu={d_gpu} scale={scale_ref}");
        assert!(d_dec_grp < 2e-3 * scale_ref, "d_dec_grp={d_dec_grp} scale={scale_ref}");
        assert!(max_abs_diff(out_grp.as_slice::<f32>(count * hidden), out_gpu_grp.as_slice::<f32>(count * hidden)) < 1e-4);
    }

    #[test]
    fn ops_attn_flash_nax_fp16_int8_sliding_and_gqa3_parity() {
        let gpu = Linear::new().expect("Metal device");
        // Exercise both gqa=3 (hd=128, full causal, Inkling-2 global) and gqa=8 (hd=64, sliding=32)
        // with count=40 (>= 16 triggers Metal 4.1 ops_attn_flash_nax!), banded rel-bias, sinks & gate.
        let configs = [
            (6usize, 2usize, 128usize, 0usize, 16usize, 48usize, 40usize),
            (16usize, 2usize, 64usize, 32usize, 16usize, 32usize, 40usize),
        ];
        for &(nq, nk, hd, sliding, d_rel, rel_extent, count) in &configs {
            let prefix = 24usize;
            let total = prefix + count;
            let q_all = det_vec(total * nq * hd, 71 + hd as u32, 0.5);
            let k_all = det_vec(total * nk * hd, 72 + hd as u32, 0.5);
            let v_all = det_vec(total * nk * hd, 73 + hd as u32, 0.5);
            let rq_all = det_vec(total * nq * d_rel, 74 + hd as u32, 0.35);
            let rel_proj = det_vec(d_rel * rel_extent, 75 + hd as u32, 0.25);
            let sinks = det_vec(total * nq, 76 + hd as u32, 0.4);
            let gates = det_vec(total * nq * hd, 77 + hd as u32, 0.6);

            let scale = (hd as f32).sqrt().recip();
            let mut ref_out = vec![0.0f32; count * nq * hd];
            for t in 0..count {
                let qpos = prefix + t;
                let k_lo = if sliding > 0 && qpos + 1 > sliding { qpos + 1 - sliding } else { 0 };
                for h in 0..nq {
                    let kh = h / (nq / nk);
                    let qv = &q_all[(qpos * nq + h) * hd..(qpos * nq + h + 1) * hd];
                    let rqv = &rq_all[(qpos * nq + h) * d_rel..(qpos * nq + h + 1) * d_rel];
                    let sink_v = sinks[qpos * nq + h];
                    let mut scores = Vec::with_capacity(qpos + 1 - k_lo);
                    let mut mx = sink_v;
                    for kp in k_lo..=qpos {
                        let kv = &k_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        let mut s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        let dist = qpos - kp;
                        if dist < rel_extent {
                            for r in 0..d_rel {
                                s += rqv[r] * rel_proj[r * rel_extent + dist];
                            }
                        }
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut denom = (sink_v - mx).exp();
                    let mut acc = vec![0.0f32; hd];
                    for (j, &s) in scores.iter().enumerate() {
                        let kp = k_lo + j;
                        let w = (s - mx).exp();
                        denom += w;
                        let vv = &v_all[(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += w * vv[d];
                        }
                    }
                    for d in 0..hd {
                        let g = gates[(qpos * nq + h) * hd + d];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        ref_out[(t * nq + h) * hd + d] = (acc[d] / denom) * sig;
                    }
                }
            }

            let k_b = upload_f32(&gpu, &k_all);
            let v_b = upload_f32(&gpu, &v_all);
            let q_chunk = upload_f32(&gpu, &q_all[prefix * nq * hd..]);
            let rq_chunk = upload_f32(&gpu, &rq_all[prefix * nq * d_rel..]);
            let rp_b = upload_f32(&gpu, &rel_proj);
            let sk_chunk = upload_f32(&gpu, &sinks[prefix * nq..]);
            let gt_chunk = upload_f32(&gpu, &gates[prefix * nq * hd..]);
            let kv_cap = if sliding > 0 { sliding + count } else { total };

            for &kv_int8 in &[0u32, 1u32, 2u32, 3u32, 4u32, 5u32] {
                let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = match kv_int8 {
                    5 => (nk * (hd / 32) * 12, nk * (hd / 32) * 8, nk * 4, nk * 2),
                    3 | 4 => (nk * (hd / 32) * 12, nk * (hd / 32) * 12, nk * 2, nk * 2),
                    2 => (nk * (hd / 2), nk * (hd / 2), nk * (hd / 32) * 4, nk * (hd / 32) * 4),
                    1 => (nk * hd, nk * hd, nk * 2, nk * 2),
                    _ => (nk * hd * 2, nk * hd * 2, nk * 2, nk * 2),
                };
                let kc = OpsBuffer::new(&gpu, kv_cap * k_slot_kv, false).unwrap();
                let vc = OpsBuffer::new(&gpu, kv_cap * v_slot_kv, false).unwrap();
                let ks = OpsBuffer::new(&gpu, kv_cap * k_slot_sc, false).unwrap();
                let vs = OpsBuffer::new(&gpu, kv_cap * v_slot_sc, false).unwrap();
                let out_b = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();

                let mut tape = OpsTape::default();
                tape.kv_write(
                    k_b.as_buf(), v_b.as_buf(), kc.as_buf(), vc.as_buf(),
                    Some(ks.as_buf()), Some(vs.as_buf()),
                    OpsAttnParams {
                        count: total as u32, base_pos: 0, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 1, has_gate: 1, kv_int8, scale, splits: 1,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.attn_flash(
                    q_chunk.as_buf(), kc.as_buf(), vc.as_buf(), Some(ks.as_buf()), Some(vs.as_buf()),
                    Some(rq_chunk.as_buf()), Some(rp_b.as_buf()), Some(sk_chunk.as_buf()), Some(gt_chunk.as_buf()),
                    out_b.as_buf(), None, None,
                    OpsAttnParams {
                        count: count as u32, base_pos: prefix as u32, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 1, has_gate: 1, kv_int8, scale, splits: 1,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.execute(&gpu, &[]).unwrap();
                let diff = max_abs_diff(out_b.as_slice::<f32>(ref_out.len()), &ref_out);
                let tol = match kv_int8 {
                    0 => 3e-3,
                    1 => 2e-2,
                    2 => 8e-2,
                    3 => 1.2e-1,
                    4 => 1.4e-1,
                    _ => 2.2e-1,
                };
                assert!(
                    diff < tol,
                    "ops_attn_flash_nax (nq={nq} nk={nk} hd={hd} sl={sliding} int8={kv_int8}) diff={diff} > {tol}"
                );
            }
        }
    }

    #[test]
    fn ops_affine4_multi_decode_greedy_head_and_bf16_k4_parity() {
        use crate::linear::Affine;
        use safetensors::Dtype;
        let gpu = Linear::new().expect("Metal device");
        let cols = 768usize; // non-512 multiple (768 = 12 * 64 = 3 * 256), matches Inkling-2's 2304 pattern!
        let ng = cols / 64;
        let x_data = det_vec(cols, 91, 0.7);
        let x_b = upload_f32(&gpu, &x_data);

        // Build 6 distinct Affine 4-bit g64 projections (varying row counts including narrow 16 & 63)
        let row_counts = [128usize, 63, 96, 16, 64, 48];
        let mut packed_bufs = Vec::new();
        let mut projs = Vec::new();
        let mut y_bufs = Vec::new();
        let mut refs = Vec::new();

        for (pi, &rows) in row_counts.iter().enumerate() {
            let mut w_u32 = vec![0u32; rows * (cols / 8)];
            let mut sc_bf16 = vec![0u16; rows * ng];
            let mut bi_bf16 = vec![0u16; rows * ng];
            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for g in 0..ng {
                    let sc = 0.05 + 0.01 * (((r + g + pi * 7) % 11) as f32);
                    let bi = -0.35 + 0.03 * (((r * 3 + g + pi) % 9) as f32);
                    let sc_u16 = (sc.to_bits() >> 16) as u16;
                    let bi_u16 = (bi.to_bits() >> 16) as u16;
                    sc_bf16[r * ng + g] = sc_u16;
                    bi_bf16[r * ng + g] = bi_u16;
                    let sc_f = f32::from_bits((sc_u16 as u32) << 16);
                    let bi_f = f32::from_bits((bi_u16 as u32) << 16);
                    for wi in 0..8 {
                        let mut word = 0u32;
                        for k in 0..8 {
                            let nib = ((r * 13 + g * 7 + wi * 5 + k * 3 + pi * 17) & 15) as u32;
                            word |= nib << (k * 4);
                            let val = (nib as f32) * sc_f + bi_f;
                            acc += val * x_data[g * 64 + wi * 8 + k];
                        }
                        w_u32[r * (cols / 8) + g * 8 + wi] = word;
                    }
                }
                ref_y[r] = acc;
            }
            let w_bytes: Vec<u8> = w_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = sc_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = bi_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let aff = Affine { bits: 4, group: 64, dtype: Dtype::BF16, scales: &s_bytes, biases: &b_bytes };
            let total_b = w_bytes.len() + s_bytes.len() + b_bytes.len() + 512;
            let pk = gpu.pack(cols, &w_bytes, Some(aff), total_b).unwrap();
            let mat = crate::checkpoint::Matrix {
                dtype: Dtype::U32,
                rows,
                width: cols,
                data: &w_bytes,
                affine: Some(aff),
                native_quant: None,
                packed: Some(&pk),
                quant: None,
            };
            projs.push(NativeProjection::matrix(&mat).unwrap());
            packed_bufs.push(pk);
            y_bufs.push(OpsBuffer::new(&gpu, rows * 4, true).unwrap());
            refs.push(ref_y);
        }

        // 1) Fused project_multi (6 projections in 1 kernel launch)
        let items: Vec<(NativeProjection, OpsBuf)> = projs
            .iter()
            .zip(y_bufs.iter())
            .map(|(&p, y)| (p, y.as_buf()))
            .collect();
        let mut tape = OpsTape::default();
        tape.project_multi(&items, x_b.as_buf(), OpsBuf::NULL, OpsBuf::NULL, 1, false);
        tape.execute(&gpu, &[]).unwrap();
        for (pi, &rows) in row_counts.iter().enumerate() {
            let got = y_bufs[pi].as_slice::<f32>(rows);
            let diff = max_abs_diff(got, &refs[pi]);
            assert!(diff < 2e-2, "project_multi[{pi}] diff={diff}");
        }

        // 2) Fused lm_head_greedy (on proj 0, 128 rows, unpadded=120, softcap=30.0)
        let unpadded = 120usize;
        let softcap = 30.0f32;
        let n_tiles = unpadded.div_ceil(512);
        let wids = OpsBuffer::new(&gpu, n_tiles * 4, true).unwrap();
        let wvals = OpsBuffer::new(&gpu, n_tiles * 4, true).unwrap();
        let lg_fb = OpsBuffer::new(&gpu, row_counts[0] * 4, true).unwrap();
        tape.clear();
        tape.lm_head_greedy(
            projs[0], x_b.as_buf(), wids.as_buf(), wvals.as_buf(), lg_fb.as_buf(),
            row_counts[0], unpadded, softcap,
        );
        tape.execute(&gpu, &[]).unwrap();
        let (exp_i, exp_v) = refs[0][..unpadded]
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, (v / softcap).tanh() * softcap))
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                if v > bv || (v == bv && i < bi) { (i, v) } else { (bi, bv) }
            });
        assert_eq!(wids.as_slice::<u32>(1)[0], exp_i);
        assert!((wvals.as_slice::<f32>(1)[0] - exp_v).abs() < 2e-2);

        // 3) High-occupancy ops_dense_bf16_decode_k4 (rows=64, cols=768 BF16)
        let drows = 64usize;
        let dw_f32 = det_vec(drows * cols, 99, 0.5);
        let dw_bf16: Vec<u16> = dw_f32.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let dw_bytes: Vec<u8> = dw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dpk = gpu.pack(cols, &dw_bytes, None, dw_bytes.len() + 256).unwrap();
        let dmat = crate::checkpoint::Matrix {
            dtype: Dtype::BF16,
            rows: drows,
            width: cols,
            data: &dw_bytes,
            affine: None,
            native_quant: None,
            packed: Some(&dpk),
            quant: None,
        };
        let dproj = NativeProjection::matrix(&dmat).unwrap();
        let dy_b = OpsBuffer::new(&gpu, drows * 4, true).unwrap();
        tape.clear();
        tape.project(dproj, x_b.as_buf(), OpsBuf::NULL, OpsBuf::NULL, dy_b.as_buf(), 1, false);
        tape.execute(&gpu, &[]).unwrap();
        let mut ref_dy = vec![0.0f32; drows];
        for r in 0..drows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                let w = f32::from_bits((dw_bf16[r * cols + c] as u32) << 16);
                acc += w * x_data[c];
            }
            ref_dy[r] = acc;
        }
        let ddiff = max_abs_diff(dy_b.as_slice::<f32>(drows), &ref_dy);
        assert!(ddiff < 2e-3, "dense_bf16_decode_k4 diff={ddiff}");
    }

    #[test]
    fn ops_attn_split_nax_serial_vs_tree_exact_parity() {
        let gpu = Linear::new().expect("Metal device");
        // Exact Inkling-2-Mini geometry: nq=24, nk=8, hd=128, d_rel=16, rel_t=true (has_sink=5),
        // testing BOTH n_splits==1 (base_pos=46, matches short_code_128!) AND n_splits>1 (base_pos=3827, matches long_4k_hi!)
        // AND branching 15-node tree (q_tiles=2!) vs serial count=1!
        let nq = 24usize;
        let nk = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let count = 15usize;
        let scale = (hd as f32).sqrt().recip();

        // Branching 15-node tree (matches real DFlash2 tree with depths 0..5 and forks!)
        let parents: [i8; 16] = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 10, -1];
        let mut depths = [0u8; 16];
        let mut anc_mask = [0u16; 16];
        for i in 0..count {
            let mut cur = i as i32;
            let mut d = 0u8;
            let mut m = 0u16;
            while cur >= 0 {
                m |= 1u16 << (cur as u32);
                let p = parents[cur as usize];
                if p >= 0 {
                    d += 1;
                }
                cur = p as i32;
            }
            depths[i] = d;
            anc_mask[i] = m;
        }
        let mut tm_buf = OpsBuffer::new(&gpu, std::mem::size_of::<OpsTreeMeta>(), true).unwrap();
        tm_buf.as_mut_slice::<OpsTreeMeta>(1)[0] = OpsTreeMeta {
            tree_mode: 1,
            parents,
            depths,
            anc_mask,
        };

        for &base_pos in &[46usize, 60, 78, 124, 252, 1020, 1036, 3826, 3835, 4092] {
            let total = base_pos + count;
            let q_new = det_vec(count * nq * hd, 101 + base_pos as u32, 3.0);
            let k_all = det_vec(total * nk * hd, 102 + base_pos as u32, 3.0);
            let v_all = det_vec(total * nk * hd, 103 + base_pos as u32, 1.5);
            let rq_new = det_vec(count * nq * d_rel, 104 + base_pos as u32, 2.0);
            let rp = det_vec(rel_extent * d_rel, 105 + base_pos as u32, 1.0);
            let mut sk_new = det_vec(count * nq, 106 + base_pos as u32, 2.0);
            // Exercise large dominant attention sinks (like Inkling-2-Mini +12.0 sinks across n_splits=1 vs 2!)
            for (idx, s) in sk_new.iter_mut().enumerate() {
                if (idx & 1) == 0 {
                    *s += 12.0;
                }
            }
            let gt_new = det_vec(count * nq * hd, 107 + base_pos as u32, 1.0);

            let k_b = upload_f32(&gpu, &k_all);
            let v_b = upload_f32(&gpu, &v_all);
            let rp_b = upload_f32(&gpu, &rp);
            let q_b = upload_f32(&gpu, &q_new);
            let rq_b = upload_f32(&gpu, &rq_new);
            let sk_b = upload_f32(&gpu, &sk_new);
            let gt_b = upload_f32(&gpu, &gt_new);

            for &(sliding, kv_int8) in &[
                (0usize, 0u32), (1024usize, 0u32),
                (0usize, 1u32), (1024usize, 1u32),
                (0usize, 2u32), (1024usize, 2u32),
                (0usize, 3u32), (1024usize, 3u32),
                (0usize, 4u32), (1024usize, 4u32),
                (0usize, 5u32), (1024usize, 5u32),
            ] {
                let kv_cap = if sliding > 0 { 4096usize } else { total + 16 };
                let (k_slot_kv, v_slot_kv, k_slot_sc, v_slot_sc) = match kv_int8 {
                    5 => (nk * (hd / 32) * 12, nk * (hd / 32) * 8, nk * 4, nk * 2),
                    3 | 4 => (nk * (hd / 32) * 12, nk * (hd / 32) * 12, nk * 2, nk * 2),
                    2 => (nk * (hd / 2), nk * (hd / 2), nk * (hd / 32) * 4, nk * (hd / 32) * 4),
                    1 => (nk * hd, nk * hd, nk * 2, nk * 2),
                    _ => (nk * hd * 2, nk * hd * 2, nk * 2, nk * 2),
                };
                let kc = OpsBuffer::new(&gpu, kv_cap * k_slot_kv, false).unwrap();
                let vc = OpsBuffer::new(&gpu, kv_cap * v_slot_kv, false).unwrap();
                let ks = OpsBuffer::new(&gpu, kv_cap * k_slot_sc, false).unwrap();
                let vs = OpsBuffer::new(&gpu, kv_cap * v_slot_sc, false).unwrap();
                let pml = OpsBuffer::new(&gpu, 16 * nq * 32 * 8, false).unwrap();
                let po = OpsBuffer::new(&gpu, 16 * nq * 32 * hd * 4, false).unwrap();

                // 1) Tree execution (15 nodes in ONE call; write KV in <=2048 chunks like real prefill so ring buffer never races!)
                let mut tape = OpsTape::default();
                let mut written = 0usize;
                while written < total {
                    let chunk = (total - written).min(2048);
                    tape.kv_write(
                        k_b.at(written * nk * hd * 4), v_b.at(written * nk * hd * 4),
                        kc.as_buf(), vc.as_buf(),
                        Some(ks.as_buf()), Some(vs.as_buf()),
                        OpsAttnParams {
                            count: chunk as u32, base_pos: written as u32, nq: nq as u32, nk: nk as u32,
                            head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                            d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                            has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                            k_clip_thresh: 0.0, v_norm_eps: 0.0,
                        },
                    );
                    written += chunk;
                }
                let out_tree = OpsBuffer::new(&gpu, count * nq * hd * 4, true).unwrap();
                tape.attn_flash_tree(
                    q_b.as_buf(), kc.as_buf(), vc.as_buf(),
                    Some(ks.as_buf()), Some(vs.as_buf()),
                    Some(rq_b.as_buf()), Some(rp_b.as_buf()),
                    Some(sk_b.as_buf()), Some(gt_b.as_buf()),
                    out_tree.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                    Some(tm_buf.as_buf()),
                    OpsAttnParams {
                        count: count as u32, base_pos: base_pos as u32, nq: nq as u32, nk: nk as u32,
                        head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                        d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                        has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                        k_clip_thresh: 0.0, v_norm_eps: 0.0,
                    },
                );
                tape.execute(&gpu, &[]).unwrap();
                let got_tree = out_tree.as_slice::<f32>(count * nq * hd).to_vec();

                // 2) Verify EVERY branch path serially with count=1 (writing each path's exact KV!)
                let paths: [&[usize]; 4] = [&[0, 1, 3, 6, 10, 14], &[0, 1, 3, 7, 12], &[0, 1, 4, 8, 13], &[0, 2, 5, 9]];
                let out1 = OpsBuffer::new(&gpu, nq * hd * 4, true).unwrap();
                let mut max_d = 0.0f32;
                let mut worst = (0usize, 0usize);
                for path in paths {
                    for (step, &node) in path.iter().enumerate() {
                        tape.clear();
                        tape.kv_write(
                            k_b.at((base_pos + node) * nk * hd * 4),
                            v_b.at((base_pos + node) * nk * hd * 4),
                            kc.as_buf(), vc.as_buf(),
                            Some(ks.as_buf()), Some(vs.as_buf()),
                            OpsAttnParams {
                                count: 1, base_pos: (base_pos + step) as u32, nq: nq as u32, nk: nk as u32,
                                head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                                d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                                has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                                k_clip_thresh: 0.0, v_norm_eps: 0.0,
                            },
                        );
                        tape.attn_flash(
                            q_b.at(node * nq * hd * 4), kc.as_buf(), vc.as_buf(),
                            Some(ks.as_buf()), Some(vs.as_buf()),
                            Some(rq_b.at(node * nq * d_rel * 4)), Some(rp_b.as_buf()),
                            Some(sk_b.at(node * nq * 4)), Some(gt_b.at(node * nq * hd * 4)),
                            out1.as_buf(), Some(pml.as_buf()), Some(po.as_buf()),
                            OpsAttnParams {
                                count: 1, base_pos: (base_pos + step) as u32, nq: nq as u32, nk: nk as u32,
                                head_dim: hd as u32, kv_cap: kv_cap as u32, sliding: sliding as u32,
                                d_rel: d_rel as u32, rel_extent: rel_extent as u32,
                                has_sink: 5, has_gate: 1, kv_int8, scale, splits: 32,
                                k_clip_thresh: 0.0, v_norm_eps: 0.0,
                            },
                        );
                        tape.execute(&gpu, &[]).unwrap();
                        let d = max_abs_diff(
                            out1.as_slice::<f32>(nq * hd),
                            &got_tree[node * nq * hd..(node + 1) * nq * hd],
                        );
                        if d > max_d {
                            max_d = d;
                            worst = (node, step);
                        }
                    }
                }
                eprintln!("tree split_nax pos={base_pos} sl={sliding} int8={kv_int8} max_diff={max_d:.3e} worst={worst:?}");
                assert!(
                    max_d == 0.0,
                    "tree split_nax mismatch pos={base_pos} sl={sliding} int8={kv_int8} worst={worst:?} diff={max_d:.3e}"
                );
            }
        }
    }

    #[test]
    fn moe_nax16_f32_parity_and_accuracy() {
        let gpu = Linear::new().expect("Metal device");
        let count = 16usize;
        let n_experts = 16usize;
        let top_k = 8usize;
        let hidden = 2304usize;
        let inter = 1152usize;
        let x_data = det_vec(count * hidden, 301, 1.5);
        let r_logits = det_vec(count * n_experts, 302, 2.0);
        let r_bias = det_vec(n_experts, 303, 0.5);

        for &(fmt, w_scale) in &[(0u32, 0.05f32), (1u32, 0.05f32), (1u32, 0.002f32)] {
            let qfmt = if fmt == 0 { QuantFormat::NvFp4 } else { QuantFormat::MxFp8 };
            let mut gate_bufs = Vec::new();
            let mut up_bufs = Vec::new();
            let mut down_bufs = Vec::new();
            let mut gate_deq = Vec::new();
            let mut up_deq = Vec::new();
            let mut down_deq = Vec::new();
            let mut planes_cpu = Vec::new();
            for e in 0..n_experts {
                let gw = det_vec(inter * hidden, 400 + e as u32 * 3, w_scale);
                let uw = det_vec(inter * hidden, 401 + e as u32 * 3, w_scale);
                let dw = det_vec(hidden * inter, 402 + e as u32 * 3, w_scale);
                let gq = QuantMatrix::from_f32(qfmt, inter, hidden, &gw).unwrap();
                let uq = QuantMatrix::from_f32(qfmt, inter, hidden, &uw).unwrap();
                let dq = QuantMatrix::from_f32(qfmt, hidden, inter, &dw).unwrap();
                let gs2 = 0.8f32 + 0.03 * e as f32;
                let us2 = 0.9f32 + 0.02 * e as f32;
                let ds2 = 0.7f32 + 0.04 * e as f32;
                gate_deq.push(gq.dequantize_f32().into_iter().map(|v| v * gs2).collect::<Vec<_>>());
                up_deq.push(uq.dequantize_f32().into_iter().map(|v| v * us2).collect::<Vec<_>>());
                down_deq.push(dq.dequantize_f32().into_iter().map(|v| v * ds2).collect::<Vec<_>>());
                let mut gb = OpsBuffer::new(&gpu, gq.as_bytes().len(), true).unwrap();
                gb.as_mut_slice::<u8>(gq.as_bytes().len()).copy_from_slice(gq.as_bytes());
                let mut ub = OpsBuffer::new(&gpu, uq.as_bytes().len(), true).unwrap();
                ub.as_mut_slice::<u8>(uq.as_bytes().len()).copy_from_slice(uq.as_bytes());
                let mut db = OpsBuffer::new(&gpu, dq.as_bytes().len(), true).unwrap();
                db.as_mut_slice::<u8>(dq.as_bytes().len()).copy_from_slice(dq.as_bytes());
                planes_cpu.push(OpsMoePlanePtr {
                    gate_addr: gb.gpu_address(),
                    up_addr: ub.gpu_address(),
                    down_addr: db.gpu_address(),
                    gate_scale2: gq.tensor_scale() * gs2,
                    up_scale2: uq.tensor_scale() * us2,
                    down_scale2: dq.tensor_scale() * ds2,
                    pad: 0,
                });
                gate_bufs.push(gb);
                up_bufs.push(ub);
                down_bufs.push(db);
            }
            let mut slabs: Vec<*mut c_void> = Vec::new();
            for b in gate_bufs.iter().chain(up_bufs.iter()).chain(down_bufs.iter()) {
                slabs.push(b.raw());
            }

            let x_b = upload_f32(&gpu, &x_data);
            let rl_b = upload_f32(&gpu, &r_logits);
            let rb_b = upload_f32(&gpu, &r_bias);
            let mut pl_b = OpsBuffer::new(&gpu, planes_cpu.len() * std::mem::size_of::<OpsMoePlanePtr>(), true).unwrap();
            pl_b.as_mut_slice::<OpsMoePlanePtr>(planes_cpu.len()).copy_from_slice(&planes_cpu);

            let ids_ref = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let wts_ref = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let ids_fus = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let wts_fus = OpsBuffer::new(&gpu, count * top_k * 4, true).unwrap();
            let xh_b = OpsBuffer::new(&gpu, count * hidden * 2, false).unwrap();
            let mid_b = OpsBuffer::new(&gpu, count * top_k * inter * 2, false).unwrap();
            let sout_b = OpsBuffer::new(&gpu, count * top_k * hidden * 4, false).unwrap();
            let ss_b = OpsBuffer::new(&gpu, count * top_k * 8, true).unwrap();
            let bk_b = OpsBuffer::new(&gpu, count * top_k * std::mem::size_of::<OpsMoeBucket>(), true).unwrap();
            let meta_b = OpsBuffer::new(&gpu, 16, true).unwrap();
            let out16 = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            let out1 = OpsBuffer::new(&gpu, hidden * 4, true).unwrap();

            let route_scale = 8.0f32;
            let gate_cap = 4.0f32;
            let up_cap = 25.0f32;
            let moe_p = OpsMoeParams {
                count: count as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
                fmt, act_mode: 1, gate_cap, up_cap,
                n_experts: n_experts as u32, fixed_buckets: 0, tile_m: 0,
                fuse_flags: 0, norm_eps: 0.0, conv_inv_scale: 0.0, pad0: 0, pad1: 0,
            };

            // Reference routing
            let mut tape = OpsTape::default();
            tape.moe_route(
                rl_b.as_buf(), Some(rb_b.as_buf()), ids_ref.as_buf(), wts_ref.as_buf(),
                OpsRouteParams { count: count as u32, n_experts: n_experts as u32, top_k: top_k as u32, use_sigmoid: 1, has_bias: 1, route_scale, top_p: 1.0 },
            );
            tape.execute(&gpu, &[]).unwrap();

            // Batch count=16 with fused route_128_buckets + nax16_f32
            tape.clear();
            tape.moe_run_grouped_small(
                x_b.as_buf(), xh_b.as_buf(), None,
                Some((rl_b.as_buf(), Some(rb_b.as_buf()), route_scale)),
                None, None,
                ids_fus.as_buf(), wts_fus.as_buf(), pl_b.as_buf(),
                mid_b.as_buf(), sout_b.as_buf(), out16.as_buf(),
                ss_b.as_buf(), bk_b.as_buf(), Some(meta_b.as_buf()),
                (count * top_k).min(n_experts), moe_p,
            );
            tape.execute(&gpu, &slabs).unwrap();

            assert_eq!(ids_ref.as_slice::<u32>(count * top_k), ids_fus.as_slice::<u32>(count * top_k), "fmt={fmt} fused route top_ids mismatch");
            let wts_diff = max_abs_diff(wts_ref.as_slice::<f32>(count * top_k), wts_fus.as_slice::<f32>(count * top_k));
            assert_eq!(wts_diff, 0.0, "fmt={fmt} fused route top_wts diff={wts_diff:.3e}");

            let got16 = out16.as_slice::<f32>(count * hidden).to_vec();
            let top_ids = ids_fus.as_slice::<u32>(count * top_k);
            let top_wts = wts_fus.as_slice::<f32>(count * top_k);

            // CPU reference
            let mut ref_out = vec![0.0f32; count * hidden];
            for t in 0..count {
                let xt = &x_data[t * hidden..(t + 1) * hidden];
                for k in 0..top_k {
                    let e = top_ids[t * top_k + k] as usize;
                    let wt = top_wts[t * top_k + k];
                    let mut mid = vec![0.0f32; inter];
                    for r in 0..inter {
                        let g: f32 = gate_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let u: f32 = up_deq[e][r * hidden..(r + 1) * hidden].iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let sg = 1.0 / (1.0 + (-g).exp());
                        mid[r] = ((g / gate_cap).tanh() * gate_cap * sg) * ((u / up_cap).tanh() * up_cap);
                    }
                    for r in 0..hidden {
                        let d: f32 = down_deq[e][r * inter..(r + 1) * inter].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                        ref_out[t * hidden + r] += d * wt;
                    }
                }
            }
            let cpu_diff = max_abs_diff(&got16, &ref_out);
            let ref_max = ref_out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            // Compare against old SIMT decode path too
            let out_simt = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            tape.clear();
            tape.moe_run(
                x_b.as_buf(), ids_ref.as_buf(), wts_ref.as_buf(), pl_b.as_buf(),
                mid_b.as_buf(), None, out_simt.as_buf(), None, None, None, 0, moe_p,
            );
            tape.execute(&gpu, &slabs).unwrap();
            let simt_vs_cpu = max_abs_diff(out_simt.as_slice::<f32>(count * hidden), &ref_out);
            let nax_vs_simt = max_abs_diff(&got16, out_simt.as_slice::<f32>(count * hidden));

            // Serial count=1 parity against count=16 (using moe_run_decode_fused just like real ordinary decode!)
            let mut max_c1_diff = 0.0f32;
            for t in 0..count {
                let mut mp1 = moe_p;
                mp1.count = 1;
                tape.clear();
                tape.moe_run_decode_fused(
                    x_b.at(t * hidden * 4),
                    ids_fus.as_buf(), wts_fus.as_buf(), pl_b.as_buf(),
                    mid_b.as_buf(), out1.as_buf(),
                    None,
                    Some((rl_b.at(t * n_experts * 4), Some(rb_b.as_buf()), route_scale)),
                    None,
                    mp1,
                );
                tape.execute(&gpu, &slabs).unwrap();
                let d = max_abs_diff(out1.as_slice::<f32>(hidden), &got16[t * hidden..(t + 1) * hidden]);
                max_c1_diff = max_c1_diff.max(d);
            }
            eprintln!("moe_nax16_f32 fmt={fmt} w_scale={w_scale} ref_max={ref_max:.4} cpu_diff={cpu_diff:.3e} simt_vs_cpu={simt_vs_cpu:.3e} nax_vs_simt={nax_vs_simt:.3e} c1_vs_c16={max_c1_diff:.3e}");
            assert!(cpu_diff < ref_max * 5e-3 + 1e-3, "fmt={fmt} w_scale={w_scale} cpu_diff={cpu_diff:.3e} ref_max={ref_max:.4}");
            assert_eq!(max_c1_diff, 0.0, "fmt={fmt} count=1 vs count=16 not bit-exact: {max_c1_diff:.3e}");
        }
    }

    #[test]
    fn ops_lora_add_parity() {
        let gpu = Linear::new().expect("Metal device");
        let (count, in_dim, out_dim, rank, scale) = (7usize, 3072usize, 2304usize, 3usize, 0.85f32);
        let x = det_vec(count * in_dim, 1, 0.15);
        let a = det_vec(rank * in_dim, 2, 0.05);
        let b = det_vec(out_dim * rank, 3, 0.12);
        let out0 = det_vec(count * out_dim, 4, 0.25);

        let mut ref_out = out0.clone();
        for t in 0..count {
            let mut h = vec![0.0f32; rank];
            for r in 0..rank {
                let mut acc = 0.0f32;
                for k in 0..in_dim {
                    acc += a[r * in_dim + k] * x[t * in_dim + k];
                }
                h[r] = acc * scale;
            }
            for o in 0..out_dim {
                let mut d = 0.0f32;
                for r in 0..rank {
                    d += b[o * rank + r] * h[r];
                }
                ref_out[t * out_dim + o] += d;
            }
        }

        let x_b = upload_f32(&gpu, &x);
        let a_b = upload_f32(&gpu, &a);
        let b_b = upload_f32(&gpu, &b);
        let out_b = upload_f32(&gpu, &out0);
        let mut tape = OpsTape::default();
        tape.lora_add(x_b.as_buf(), a_b.as_buf(), b_b.as_buf(), out_b.as_buf(), count, in_dim, out_dim, rank, scale);
        tape.execute(&gpu, &[]).unwrap();
        let diff = max_abs_diff(out_b.as_slice::<f32>(count * out_dim), &ref_out);
        assert!(diff < 1e-4, "ops_lora_add diff={diff} > 1e-4");
    }

    #[test]
    fn n2_kernels_cpu_oracle_parity() {
        use half::f16;
        let gpu = Linear::new().expect("Metal device");
        let upload_u8 = |g: &Linear, data: &[u8]| {
            let mut b = OpsBuffer::new(g, data.len().max(4), true).unwrap();
            b.as_mut_slice::<u8>(data.len()).copy_from_slice(data);
            b
        };
        let upload_u32 = |g: &Linear, data: &[u32]| {
            let mut b = OpsBuffer::new(g, data.len() * 4, true).unwrap();
            b.as_mut_slice::<u32>(data.len()).copy_from_slice(data);
            b
        };
        let upload_f16 = |g: &Linear, data: &[f32]| {
            let mut b = OpsBuffer::new(g, data.len() * 2, true).unwrap();
            let dst = b.as_mut_slice::<u16>(data.len());
            for (d, &v) in dst.iter_mut().zip(data.iter()) {
                *d = f16::from_f32(v).to_bits();
            }
            b
        };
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
        const NF5: [f32; 32] = [
            -3.228_500_8, -2.654_839_3, -2.278_754_7, -1.988_056_2,
            -1.745_717_4, -1.534_792_2, -1.345_715_6, -1.172_998,
            -1.012_545, -0.86154733, -0.71790965, -0.579_603_3,
            -0.44575225, -0.315_462_2, -0.18784891, -0.06231905,
             0.06231905,  0.18784891,  0.315_462_2,  0.44575225,
             0.579_603_3,  0.71790965,  0.86154733,  1.012_545,
             1.172_998,  1.345_715_6,  1.534_792_2,  1.745_717_4,
             1.988_056_2,  2.278_754_7,  2.654_839_3,  3.228_500_8,
        ];

        // 1. rot_q (qdim=3, hdim=128 -> dim=384, count=8)
        {
            let (count, qdim, hdim) = (8usize, 3usize, 128usize);
            let dim = qdim * hdim;
            let x = det_vec(count * dim, 11, 0.5);
            let sg: Vec<f32> = (0..dim).map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let qmat = det_vec(qdim * qdim, 12, 0.6);
            let mut ref_out = vec![0.0f32; count * dim];
            let inv_s = (hdim as f32).sqrt().recip();
            for t in 0..count {
                let mut hbuf: Vec<f32> = (0..dim).map(|k| x[t * dim + k] * sg[k]).collect();
                for blk in 0..qdim {
                    let b = blk * hdim;
                    let mut step = 1;
                    while step < hdim {
                        for i in (0..hdim).step_by(step * 2) {
                            for j in 0..step {
                                let a = hbuf[b + i + j];
                                let c = hbuf[b + i + j + step];
                                hbuf[b + i + j] = a + c;
                                hbuf[b + i + j + step] = a - c;
                            }
                        }
                        step *= 2;
                    }
                }
                for i in 0..qdim {
                    for b in 0..hdim {
                        let mut acc = 0.0f32;
                        for j in 0..qdim { acc += qmat[i * qdim + j] * hbuf[j * hdim + b]; }
                        ref_out[t * dim + i * hdim + b] = acc * inv_s;
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let sb = upload_f32(&gpu, &sg);
            let qb = upload_f32(&gpu, &qmat); let ob = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_rot_q(xb.as_buf(), sb.as_buf(), qb.as_buf(), ob.as_buf(), count, qdim, hdim);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * dim), &ref_out);
            assert!(d < 1e-4, "n2_rot_q diff={d}");
        }

        // 2. NF4 g=128 (rows=64, cols=256, count=1 [d1], count=4 [dm4], count=8 [gemm], count=33 [gemm+tail])
        let mut nf4_d1_ref: Option<Vec<f32>> = None;
        for &count in &[1usize, 4usize, 8usize, 33usize] {
            let (rows, cols) = (64usize, 256usize);
            let ng = cols / 128; let n_c32 = cols / 32;
            let x = det_vec(count * cols, 21, 0.3);
            let sc: Vec<f32> = det_vec((rows / 32) * ng * 32, 22, 0.05).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut pay = vec![0u8; (rows / 32) * n_c32 * 512];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 37 + 13) & 0xFF) as u8; }
            let mut ref_out = vec![0.0f32; count * rows];
            for r in 0..rows {
                let rb = r / 32; let rl = r % 32;
                for g in 0..ng {
                    let s = sc[(rb * ng + g) * 32 + rl];
                    for sub in 0..4 {
                        let c32 = g * 4 + sub;
                        let off = (rb * n_c32 + c32) * 512 + rl * 16;
                        for k in 0..16 {
                            let b = pay[off + k];
                            let w0 = NF4[(b & 15) as usize] * s;
                            let w1 = NF4[(b >> 4) as usize] * s;
                            for t in 0..count {
                                ref_out[t * rows + r] += w0 * x[t * cols + c32 * 32 + 2 * k] + w1 * x[t * cols + c32 * 32 + 2 * k + 1];
                            }
                        }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let sb = upload_f16(&gpu, &sc);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_nf_gemv(4, xb.as_buf(), pb.as_buf(), sb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let got = ob.as_slice::<f32>(count * rows);
            let d = max_abs_diff(got, &ref_out);
            let tol = if count >= 9 { 5e-3 } else { 1e-4 };
            assert!(d < tol, "n2_nf4 count={count} diff={d}");
            if count == 1 {
                nf4_d1_ref = Some(got.to_vec());
            } else if count <= 4 {
                let d_vs_d1 = max_abs_diff(&got[..rows], nf4_d1_ref.as_ref().unwrap());
                assert!(d_vs_d1 < 1e-5, "n2_nf4_dm4 count={count} row0 vs d1 diff={d_vs_d1}");
            }
        }
        // 2b. NF4 draft LUT (aux2=1) count=1 [d1] vs count=4 [dm]
        {
            const DRAFT_NF4: [f32; 16] = [
                -2.732_589_5, -2.069_017_2, -1.618_046_4, -1.256_231_2,
                -0.942_340_5, -0.656_759_1, -0.388_048_3, -0.128_395,
                 0.128_395,  0.388_048_3,  0.656_759_1,  0.942_340_5,
                 1.256_231_2,  1.618_046_4,  2.069_017_2,  2.732_589_5,
            ];
            let (rows, cols, count) = (64usize, 256usize, 4usize);
            let ng = cols / 128; let n_c32 = cols / 32;
            let x = det_vec(count * cols, 23, 0.3);
            let sc: Vec<f32> = det_vec((rows / 32) * ng * 32, 24, 0.05).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut pay = vec![0u8; (rows / 32) * n_c32 * 512];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 29 + 17) & 0xFF) as u8; }
            let mut ref_out = vec![0.0f32; count * rows];
            for r in 0..rows {
                let rb = r / 32; let rl = r % 32;
                for g in 0..ng {
                    let s = sc[(rb * ng + g) * 32 + rl];
                    for sub in 0..4 {
                        let c32 = g * 4 + sub;
                        let off = (rb * n_c32 + c32) * 512 + rl * 16;
                        for k in 0..16 {
                            let b = pay[off + k];
                            let w0 = DRAFT_NF4[(b & 15) as usize] * s;
                            let w1 = DRAFT_NF4[(b >> 4) as usize] * s;
                            for t in 0..count {
                                ref_out[t * rows + r] += w0 * x[t * cols + c32 * 32 + 2 * k] + w1 * x[t * cols + c32 * 32 + 2 * k + 1];
                            }
                        }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let sb = upload_f16(&gpu, &sc);
            let o1 = OpsBuffer::new(&gpu, rows * 4, true).unwrap();
            let o4 = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_nf4_gemv_draft(xb.as_buf(), pb.as_buf(), sb.as_buf(), o1.as_buf(), 1, rows, cols, false);
            tape.n2_nf4_gemv_draft(xb.as_buf(), pb.as_buf(), sb.as_buf(), o4.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let g1 = o1.as_slice::<f32>(rows);
            let g4 = o4.as_slice::<f32>(count * rows);
            let d = max_abs_diff(g4, &ref_out);
            let d_vs_d1 = max_abs_diff(&g4[..rows], g1);
            assert!(d < 1e-4, "n2_nf4_draft count=4 diff={d}");
            assert!(d_vs_d1 < 1e-5, "n2_nf4_draft count=4 row0 vs d1 diff={d_vs_d1}");
        }

        // 3. NF5 g=64 (rows=64, cols=128, count=1 [d1], count=4 [dm4], count=8 [gemm], count=33 [gemm+tail])
        let mut nf5_d1_ref: Option<Vec<f32>> = None;
        for &count in &[1usize, 4usize, 8usize, 33usize] {
            let (rows, cols) = (64usize, 128usize);
            let ng = cols / 64;
            let x = det_vec(count * cols, 31, 0.3);
            let sc: Vec<f32> = det_vec((rows / 32) * ng * 32, 32, 0.05).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut pay = vec![0u8; (rows / 32) * ng * 1280];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 53 + 7) & 0xFF) as u8; }
            let mut ref_out = vec![0.0f32; count * rows];
            for r in 0..rows {
                let rb = r / 32; let rl = r % 32;
                for g in 0..ng {
                    let s = sc[(rb * ng + g) * 32 + rl];
                    let base = (rb * ng + g) * 1280;
                    let hi = u64::from_le_bytes(pay[base + 1024 + rl * 8..base + 1024 + rl * 8 + 8].try_into().unwrap());
                    for k in 0..64 {
                        let lo4 = if k < 32 {
                            (pay[base + rl * 16 + k / 2] >> (4 * (k % 2))) & 15
                        } else {
                            (pay[base + 512 + rl * 16 + (k - 32) / 2] >> (4 * ((k - 32) % 2))) & 15
                        };
                        let w = NF5[(lo4 as usize) | ((((hi >> k) & 1) as usize) << 4)] * s;
                        for t in 0..count { ref_out[t * rows + r] += w * x[t * cols + g * 64 + k]; }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let sb = upload_f16(&gpu, &sc);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_nf_gemv(5, xb.as_buf(), pb.as_buf(), sb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let got = ob.as_slice::<f32>(count * rows);
            let d = max_abs_diff(got, &ref_out);
            let tol = if count >= 9 { 5e-3 } else { 1e-4 };
            assert!(d < tol, "n2_nf5 count={count} diff={d}");
            if count == 1 {
                nf5_d1_ref = Some(got.to_vec());
            } else if count <= 4 {
                let d_vs_d1 = max_abs_diff(&got[..rows], nf5_d1_ref.as_ref().unwrap());
                assert!(d_vs_d1 < 1e-5, "n2_nf5_dm4 count={count} row0 vs d1 diff={d_vs_d1}");
            }
        }

        // 4. NF3 g=128 (rows=64, cols=256, count=8)
        {
            let (rows, cols, count) = (64usize, 256usize, 8usize);
            let ng = cols / 128;
            let x = det_vec(count * cols, 41, 0.3);
            let sc: Vec<f32> = det_vec((rows / 32) * ng * 32, 42, 0.05).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut pay = vec![0u8; (rows / 32) * ng * 1536];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 71 + 19) & 0xFF) as u8; }
            let mut ref_out = vec![0.0f32; count * rows];
            for r in 0..rows {
                let rb = r / 32; let rl = r % 32;
                for g in 0..ng {
                    let s = sc[(rb * ng + g) * 32 + rl];
                    let base = (rb * ng + g) * 1536;
                    for k in 0..128 {
                        let b2 = if k < 64 { pay[base + rl * 16 + k / 4] } else { pay[base + 512 + rl * 16 + (k - 64) / 4] };
                        let v2 = (b2 >> (2 * (k % 4))) & 3;
                        let v1 = (pay[base + 1024 + rl * 16 + k / 8] >> (k % 8)) & 1;
                        let w = NF3[(v2 | (v1 << 2)) as usize] * s;
                        for t in 0..count { ref_out[t * rows + r] += w * x[t * cols + g * 128 + k]; }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let sb = upload_f16(&gpu, &sc);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_nf_gemv(3, xb.as_buf(), pb.as_buf(), sb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_out);
            assert!(d < 1e-4, "n2_nf3 diff={d}");
        }

        // 5. Trellis ALL 5 rates (4, 5, 6, 7, 8) + CPU oracle
        let mut lut_i8 = vec![0i8; 4096];
        for (i, v) in lut_i8.iter_mut().enumerate() { *v = (((i * 29 + 11) % 200) as i32 - 100) as i8; }
        let lut_u32: Vec<u32> = lut_i8.chunks_exact(4).map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect();
        let lut_b = upload_u32(&gpu, &lut_u32);
        let scramble = |st: u32| -> u32 {
            let mut m = st & 0xFFFF;
            m ^= m >> 8; m = (m * 0x88B5) & 0xFFFF;
            m ^= m >> 7; m = (m * 0xDB2D) & 0xFFFF;
            m ^= m >> 9; m
        };
        let load_tile_cpu = |pay: &[u8], rb: usize, rl: usize, tile: usize, n_tiles: usize, rate: usize| -> Vec<u8> {
            let tbase = (rb * n_tiles + tile) * 32 * 18 * rate;
            let c_stride = 32 * 2 * rate;
            let mut raw = Vec::with_capacity(18 * rate);
            for g in 0..9 {
                let b = tbase + g * c_stride;
                let rev = |s: &[u8]| s.iter().rev().copied().collect::<Vec<u8>>();
                match rate {
                    4 => { raw.extend(rev(&pay[b + rl * 8..b + rl * 8 + 4])); raw.extend(rev(&pay[b + rl * 8 + 4..b + rl * 8 + 8])); }
                    5 => { raw.extend(rev(&pay[b + rl * 8..b + rl * 8 + 4])); raw.extend(rev(&pay[b + rl * 8 + 4..b + rl * 8 + 8])); raw.extend(rev(&pay[b + 256 + rl * 2..b + 256 + rl * 2 + 2])); }
                    6 => { raw.extend(rev(&pay[b + rl * 8..b + rl * 8 + 4])); raw.extend(rev(&pay[b + rl * 8 + 4..b + rl * 8 + 8])); raw.extend(rev(&pay[b + 256 + rl * 4..b + 256 + rl * 4 + 4])); }
                    7 => { raw.extend(rev(&pay[b + rl * 8..b + rl * 8 + 4])); raw.extend(rev(&pay[b + rl * 8 + 4..b + rl * 8 + 8])); raw.extend(rev(&pay[b + 256 + rl * 4..b + 256 + rl * 4 + 4])); raw.extend(rev(&pay[b + 384 + rl * 2..b + 384 + rl * 2 + 2])); }
                    _ => { for j in 0..4 { raw.extend(rev(&pay[b + rl * 16 + j * 4..b + rl * 16 + j * 4 + 4])); } }
                }
            }
            raw
        };
        for rate in 4..=8usize {
            let (rows, cols, count) = (32usize, 576usize, 2usize);
            let mut pay = vec![0u8; rows * 18 * rate];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 97 + rate * 13) & 0xFF) as u8; }
            let x = det_vec(count * cols, 50 + rate as u32, 0.25);
            let alpha: Vec<f32> = det_vec(rows, 60 + rate as u32, 0.04).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut ref_out = vec![0.0f32; count * rows];
            let nb = 18 * rate; let nbits = 144 * rate;
            for r in 0..rows {
                let raw = load_tile_cpu(&pay, r / 32, r % 32, 0, 1, rate);
                for st_i in 0..144 {
                    let off = (st_i * rate + rate + nbits - 16) % nbits;
                    let bi = off >> 3; let sh = off & 7;
                    let val = ((raw[bi] as u32) << 16) | ((raw[(bi + 1) % nb] as u32) << 8) | (raw[(bi + 2) % nb] as u32);
                    let m = scramble((val >> (8 - sh)) & 0xFFFF);
                    let idx = (m & 1023) as usize; let rot = ((m >> 14) & 3) as usize; let sgn = (m >> 10) & 15;
                    for j in 0..4 {
                        let mut w = (lut_i8[idx * 4 + ((j + rot) & 3)] as f32) / 32.0;
                        if ((sgn >> j) & 1) != 0 { w = -w; }
                        for t in 0..count { ref_out[t * rows + r] += w * alpha[r] * x[t * cols + st_i * 4 + j]; }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let ab = upload_f16(&gpu, &alpha);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_trellis_gemv(xb.as_buf(), pb.as_buf(), ab.as_buf(), lut_b.as_buf(), ob.as_buf(), count, rows, cols, rate as u32, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_out);
            assert!(d < 1e-3, "n2_trellis rate={rate} diff={d}");
        }

        // 6. MoE Trellis Gate+Up+Act & Down (count=1 [dn_part+reduce] & count=20 [bucket+batched])
        {
            let (n_exp, top_k, inter, cols) = (4usize, 2usize, 32usize, 576usize);
            let rates = [4usize, 5, 6, 8];
            let mut gu_pay = Vec::new();
            let mut dn_pay = Vec::new();
            let mut meta = vec![0u32; n_exp * 4];
            let mut gu_al = Vec::new();
            let mut dn_al = Vec::new();
            for e in 0..n_exp {
                let r = rates[e];
                meta[e * 4] = r as u32;
                meta[e * 4 + 1] = r as u32;
                meta[e * 4 + 2] = gu_pay.len() as u32;
                meta[e * 4 + 3] = dn_pay.len() as u32;
                let gu_len = (2 * inter) * 18 * r;
                let dn_len = inter * 18 * r;
                for i in 0..gu_len { gu_pay.push(((i * 41 + e * 73 + 11) & 0xFF) as u8); }
                for i in 0..dn_len { dn_pay.push(((i * 67 + e * 29 + 5) & 0xFF) as u8); }
                let ga: Vec<f32> = det_vec(2 * inter, 80 + e as u32, 0.04).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
                let da: Vec<f32> = det_vec(inter, 90 + e as u32, 0.04).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
                gu_al.extend(ga);
                dn_al.extend(da);
            }
            let decode_exp_row = |pay: &[u8], e_off: usize, rate: usize, row: usize| -> Vec<f32> {
                let raw = load_tile_cpu(&pay[e_off..], row / 32, row % 32, 0, 1, rate);
                let nb = 18 * rate; let nbits = 144 * rate;
                let mut w_row = vec![0.0f32; cols];
                for st_i in 0..144 {
                    let off = (st_i * rate + rate + nbits - 16) % nbits;
                    let bi = off >> 3; let sh = off & 7;
                    let val = ((raw[bi] as u32) << 16) | ((raw[(bi + 1) % nb] as u32) << 8) | (raw[(bi + 2) % nb] as u32);
                    let m = scramble((val >> (8 - sh)) & 0xFFFF);
                    let idx = (m & 1023) as usize; let rot = ((m >> 14) & 3) as usize; let sgn = (m >> 10) & 15;
                    for j in 0..4 {
                        let mut w = (lut_i8[idx * 4 + ((j + rot) & 3)] as f32) / 32.0;
                        if ((sgn >> j) & 1) != 0 { w = -w; }
                        w_row[st_i * 4 + j] = w;
                    }
                }
                w_row
            };
            let gu_pb = upload_u8(&gpu, &gu_pay);
            let dn_pb = upload_u8(&gpu, &dn_pay);
            let gu_ab = upload_f16(&gpu, &gu_al);
            let dn_ab = upload_f16(&gpu, &dn_al);
            let metab = upload_u32(&gpu, &meta);
            let (g_cap, u_cap) = (4.0f32, 25.0f32);
            let moe_act = |gv: f32, uv: f32| -> f32 {
                let g = (gv / g_cap).tanh() * g_cap;
                let u = (uv / u_cap).tanh() * u_cap;
                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                g * sig * u
            };
            for &count in &[1usize, 4usize, 20usize] {
                let total_slots = count * top_k;
                let x = det_vec(count * cols, 100 + count as u32, 0.2);
                let top_ids: Vec<u32> = (0..total_slots).map(|s| ((s * 3 + 1) % n_exp) as u32).collect();
                let top_wts: Vec<f32> = (0..total_slots).map(|s| 0.2 + 0.1 * ((s % 5) as f32)).collect();
                let mut ref_mid = vec![0.0f32; total_slots * inter];
                for s in 0..total_slots {
                    let tok = s / top_k; let eid = top_ids[s] as usize;
                    let rate = rates[eid]; let e_off = meta[eid * 4 + 2] as usize;
                    for r in 0..inter {
                        let wg = decode_exp_row(&gu_pay, e_off, rate, r);
                        let wu = decode_exp_row(&gu_pay, e_off, rate, r + inter);
                        let mut gv = 0.0f32; let mut uv = 0.0f32;
                        for k in 0..cols {
                            gv += wg[k] * x[tok * cols + k];
                            uv += wu[k] * x[tok * cols + k];
                        }
                        ref_mid[s * inter + r] = moe_act(gv * gu_al[eid * 2 * inter + r], uv * gu_al[eid * 2 * inter + inter + r]);
                    }
                }
                let mid_rot = det_vec(total_slots * cols, 120 + count as u32, 0.2);
                let mut ref_dn = vec![0.0f32; count * inter];
                for tok in 0..count {
                    for k in 0..top_k {
                        let s = tok * top_k + k; let eid = top_ids[s] as usize;
                        let rate = rates[eid]; let e_off = meta[eid * 4 + 3] as usize;
                        for r in 0..inter {
                            let wd = decode_exp_row(&dn_pay, e_off, rate, r);
                            let mut a = 0.0f32;
                            for c in 0..cols { a += wd[c] * mid_rot[s * cols + c]; }
                            ref_dn[tok * inter + r] += a * dn_al[eid * inter + r] * top_wts[s];
                        }
                    }
                }
                let xb = upload_f32(&gpu, &x);
                let idb = upload_u32(&gpu, &top_ids);
                let wtb = upload_f32(&gpu, &top_wts);
                let mrb = upload_f32(&gpu, &mid_rot);
                let midb = OpsBuffer::new(&gpu, total_slots * inter * 4, true).unwrap();
                let outb = OpsBuffer::new(&gpu, count * inter * 4, true).unwrap();
                let mut tape = OpsTape::default();
                tape.n2_moe_trellis_gu_act(xb.as_buf(), idb.as_buf(), gu_pb.as_buf(), gu_ab.as_buf(), metab.as_buf(), lut_b.as_buf(), midb.as_buf(), count, top_k, inter, cols, g_cap, u_cap);
                tape.n2_moe_trellis_dn_acc(mrb.as_buf(), idb.as_buf(), wtb.as_buf(), dn_pb.as_buf(), dn_ab.as_buf(), metab.as_buf(), lut_b.as_buf(), outb.as_buf(), count, top_k, inter, cols);
                tape.execute(&gpu, &[]).unwrap();
                let dg = max_abs_diff(midb.as_slice::<f32>(total_slots * inter), &ref_mid);
                let dd = max_abs_diff(outb.as_slice::<f32>(count * inter), &ref_dn);
                let tol_g = if count >= 2 { 5e-3 } else { 1e-3 };
                let tol_d = if count >= 2 { 5e-3 } else { 1e-4 };
                assert!(dg < tol_g, "n2_moe_gu count={count} diff={dg}");
                assert!(dd < tol_d, "n2_moe_dn count={count} diff={dd}");
            }
        }

        // 7. dense_f16_gemv
        {
            let (rows, cols, count) = (17usize, 128usize, 3usize);
            let x = det_vec(count * cols, 71, 0.3);
            let w: Vec<f32> = det_vec(rows * cols, 72, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect();
            let mut ref_out = vec![0.0f32; count * rows];
            for t in 0..count {
                for r in 0..rows {
                    let mut a = 0.0f32;
                    for k in 0..cols { a += w[r * cols + k] * x[t * cols + k]; }
                    ref_out[t * rows + r] = a;
                }
            }
            let xb = upload_f32(&gpu, &x); let wb = upload_f16(&gpu, &w);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_dense_f16_gemv(xb.as_buf(), wb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_out);
            assert!(d < 1e-4, "n2_dense_f16 diff={d}");
        }

        // 8. n2_draft_tap_mix CPU oracle
        {
            let (count, h, eps) = (3usize, 128usize, 1e-6f32);
            let t0 = det_vec(count * h, 141, 0.5);
            let t1 = det_vec(count * h, 142, 0.5);
            let t2 = det_vec(count * h, 143, 0.5);
            let t3 = det_vec(count * h, 144, 0.5);
            let mix = det_vec(16 * h, 145, 0.4);
            let norms = det_vec(4 * h, 146, 0.8);
            let taps = [&t0, &t1, &t2, &t3];
            let mut ref_out = vec![0.0f32; 4 * count * h];
            for tok in 0..count {
                let mut inv = [0.0f32; 4];
                for i in 0..4 {
                    let sq: f32 = taps[i][tok * h..(tok + 1) * h].iter().map(|v| v * v).sum();
                    inv[i] = (sq / h as f32 + eps).sqrt().recip();
                }
                for m in 0..4 {
                    let mut buf = vec![0.0f32; h];
                    let mut sq = 0.0f32;
                    for c in 0..h {
                        let mut v = 0.0f32;
                        for i in 0..4 {
                            v += (taps[i][tok * h + c] * inv[i]) * mix[(m * 4 + i) * h + c];
                        }
                        buf[c] = v;
                        sq += v * v;
                    }
                    let inv_m = (sq / h as f32 + eps).sqrt().recip();
                    for c in 0..h {
                        ref_out[(m * count + tok) * h + c] = buf[c] * inv_m * norms[m * h + c];
                    }
                }
            }
            let b0 = upload_f32(&gpu, &t0); let b1 = upload_f32(&gpu, &t1);
            let b2 = upload_f32(&gpu, &t2); let b3 = upload_f32(&gpu, &t3);
            let bm = upload_f32(&gpu, &mix); let bn = upload_f32(&gpu, &norms);
            let ob = OpsBuffer::new(&gpu, 4 * count * h * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_draft_tap_mix(b0.as_buf(), b1.as_buf(), b2.as_buf(), b3.as_buf(), bm.as_buf(), bn.as_buf(), ob.as_buf(), count, h, eps);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(4 * count * h), &ref_out);
            assert!(d < 1e-4, "n2_draft_tap_mix diff={d}");
        }

        // 9. NF3 dm4 (count=4), Trellis dm4 (count=4, rate=8), and n2_head_scatter_greedy_multi
        {
            let (rows, cols, count) = (64usize, 256usize, 4usize);
            let ng = cols / 128;
            let x = det_vec(count * cols, 151, 0.3);
            let sc: Vec<f32> = det_vec((rows / 32) * ng * 32, 152, 0.05).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut pay = vec![0u8; (rows / 32) * ng * 1536];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 73 + 23) & 0xFF) as u8; }
            let mut ref_out = vec![0.0f32; count * rows];
            for r in 0..rows {
                let rb = r / 32; let rl = r % 32;
                for g in 0..ng {
                    let s = sc[(rb * ng + g) * 32 + rl];
                    let base = (rb * ng + g) * 1536;
                    for k in 0..128 {
                        let b2 = if k < 64 { pay[base + rl * 16 + k / 4] } else { pay[base + 512 + rl * 16 + (k - 64) / 4] };
                        let v2 = (b2 >> (2 * (k % 4))) & 3;
                        let v1 = (pay[base + 1024 + rl * 16 + k / 8] >> (k % 8)) & 1;
                        let w = NF3[(v2 | (v1 << 2)) as usize] * s;
                        for t in 0..count { ref_out[t * rows + r] += w * x[t * cols + g * 128 + k]; }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let sb = upload_f16(&gpu, &sc);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_nf_gemv(3, xb.as_buf(), pb.as_buf(), sb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_out);
            assert!(d < 1e-4, "n2_nf3_dm4 count=4 diff={d}");
        }
        {
            let (rows, cols, count, rate) = (128usize, 576usize, 4usize, 8usize);
            let mut pay = vec![0u8; rows * 18 * rate];
            for (i, b) in pay.iter_mut().enumerate() { *b = ((i * 89 + 31) & 0xFF) as u8; }
            let x = det_vec(count * cols, 161, 0.25);
            let alpha: Vec<f32> = det_vec(rows, 162, 0.04).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()).collect();
            let mut ref_out = vec![0.0f32; count * rows];
            let nb = 18 * rate; let nbits = 144 * rate;
            for r in 0..rows {
                let raw = load_tile_cpu(&pay, r / 32, r % 32, 0, 1, rate);
                for st_i in 0..144 {
                    let off = (st_i * rate + rate + nbits - 16) % nbits;
                    let bi = off >> 3; let sh = off & 7;
                    let val = ((raw[bi] as u32) << 16) | ((raw[(bi + 1) % nb] as u32) << 8) | (raw[(bi + 2) % nb] as u32);
                    let m = scramble((val >> (8 - sh)) & 0xFFFF);
                    let idx = (m & 1023) as usize; let rot = ((m >> 14) & 3) as usize; let sgn = (m >> 10) & 15;
                    for j in 0..4 {
                        let mut w = (lut_i8[idx * 4 + ((j + rot) & 3)] as f32) / 32.0;
                        if ((sgn >> j) & 1) != 0 { w = -w; }
                        for t in 0..count { ref_out[t * rows + r] += w * alpha[r] * x[t * cols + st_i * 4 + j]; }
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let pb = upload_u8(&gpu, &pay); let ab = upload_f16(&gpu, &alpha);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_trellis_gemv(xb.as_buf(), pb.as_buf(), ab.as_buf(), lut_b.as_buf(), ob.as_buf(), count, rows, cols, rate as u32, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_out);
            assert!(d < 5e-3, "n2_trellis_dm4 count=4 diff={d}");
        }
        {
            let (count, n4, n3, nt, n0) = (3usize, 128usize, 200usize, 300usize, 36usize);
            let vocab = n4 + n3 + nt + n0;
            let n_tiles = vocab.div_ceil(512);
            let softcap = 30.0f32;
            let t1 = det_vec(count * n4, 171, 20.0);
            let t2 = det_vec(count * n3, 172, 20.0);
            let t3 = det_vec(count * nt, 173, 20.0);
            let t0 = det_vec(count * n0, 174, 20.0);
            let inv_perm: Vec<u32> = (0..vocab as u32).map(|i| (i * 37 + 13) % vocab as u32).collect();
            let b1 = upload_f32(&gpu, &t1); let b2 = upload_f32(&gpu, &t2);
            let b3 = upload_f32(&gpu, &t3); let b0 = upload_f32(&gpu, &t0);
            let ip = upload_u32(&gpu, &inv_perm);
            let wids = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
            let wvals = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_head_scatter_greedy_multi(b1.as_buf(), b2.as_buf(), b3.as_buf(), b0.as_buf(), ip.as_buf(), wids.as_buf(), wvals.as_buf(), count, n4, n3, nt, vocab, softcap);
            tape.execute(&gpu, &[]).unwrap();
            let wi = wids.as_slice::<u32>(count * n_tiles);
            let wv = wvals.as_slice::<f32>(count * n_tiles);
            for tok in 0..count {
                let mut best_v = f32::NEG_INFINITY; let mut best_i = 0u32;
                #[expect(clippy::needless_range_loop)]
                for idx in 0..vocab {
                    let sr = inv_perm[idx] as usize;
                    let raw = if sr < n4 { t1[tok * n4 + sr] }
                        else if sr < n4 + n3 { t2[tok * n3 + (sr - n4)] }
                        else if sr < n4 + n3 + nt { t3[tok * nt + (sr - n4 - n3)] }
                        else { t0[tok * n0 + (sr - n4 - n3 - nt)] };
                    let v = (raw / softcap).tanh() * softcap;
                    if v > best_v || (v == best_v && (idx as u32) < best_i) { best_v = v; best_i = idx as u32; }
                }
                let mut g_v = f32::NEG_INFINITY; let mut g_i = 0u32;
                for ti in 0..n_tiles {
                    let v = wv[tok * n_tiles + ti]; let id = wi[tok * n_tiles + ti];
                    if v > g_v || (v == g_v && id < g_i) { g_v = v; g_i = id; }
                }
                assert_eq!(g_i, best_i, "n2_head_scatter_greedy_multi tok={tok} id mismatch");
                assert!((g_v - best_v).abs() < 1e-3, "n2_head_scatter_greedy_multi tok={tok} val diff");
            }
        }

        // 10. Wave 2A: n2_msg_ctrl_down_batch_f16 + n2_msg_gate_batch_f16, n2_dense_f16_gemv_dm4,
        //     n2_rms_rot_q, and n2_moe_trellis_dn_acc_sconv.
        {
            let (h, rank, count, eps) = (64usize, 16usize, 4usize, 1e-5f32);
            let xs: [Vec<f32>; 3] = [det_vec(count * h, 201, 0.5), det_vec(count * h, 202, 0.5), det_vec(count * h, 203, 0.5)];
            let ms: [Vec<f32>; 3] = [det_vec(count * h, 211, 0.5), det_vec(count * h, 212, 0.5), det_vec(count * h, 213, 0.5)];
            let dws: [Vec<f32>; 3] = [
                det_vec(rank * 2 * h, 221, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(rank * 2 * h, 222, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(rank * 2 * h, 223, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
            ];
            let fws: [Vec<f32>; 3] = [
                det_vec(h * rank, 231, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(h * rank, 232, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(h * rank, 233, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
            ];
            let gws: [Vec<f32>; 3] = [
                det_vec(h * rank, 241, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(h * rank, 242, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
                det_vec(h * rank, 243, 0.2).into_iter().map(|v| f16::from_f32(v).to_f32()).collect(),
            ];
            let xbs: Vec<_> = xs.iter().map(|v| upload_f32(&gpu, v)).collect();
            let mbs: Vec<_> = ms.iter().map(|v| upload_f32(&gpu, v)).collect();
            let dwbs: Vec<_> = dws.iter().map(|v| upload_f16(&gpu, v)).collect();
            let fwbs: Vec<_> = fws.iter().map(|v| upload_f16(&gpu, v)).collect();
            let gwbs: Vec<_> = gws.iter().map(|v| upload_f16(&gpu, v)).collect();
            let hbs: Vec<_> = (0..3).map(|_| OpsBuffer::new(&gpu, count * rank * 4, true).unwrap()).collect();
            let obs: Vec<_> = (0..3).map(|_| OpsBuffer::new(&gpu, count * h * 4, true).unwrap()).collect();
            for &tc in &[1usize, count] {
                let mut tape = OpsTape::default();
                let d_items: Vec<_> = (0..3).map(|c| (xbs[c].as_buf(), mbs[c].as_buf(), dwbs[c].as_buf(), hbs[c].as_buf())).collect();
                let g_items: Vec<_> = (0..3).map(|c| (xbs[c].as_buf(), mbs[c].as_buf(), hbs[c].as_buf(), fwbs[c].as_buf(), gwbs[c].as_buf(), obs[c].as_buf())).collect();
                tape.n2_msg_ctrl_down_batch_f16(&d_items, tc, h, rank, eps);
                tape.n2_msg_gate_batch_f16(&g_items, tc, h, rank);
                tape.execute(&gpu, &[]).unwrap();
                for c in 0..3 {
                    let mut ref_o = vec![0.0f32; tc * h];
                    for t in 0..tc {
                        let xv = &xs[c][t * h..(t + 1) * h];
                        let mv = &ms[c][t * h..(t + 1) * h];
                        let inv_x = (xv.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt().recip();
                        let inv_m = (mv.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt().recip();
                        let mut hid = vec![0.0f32; rank];
                        for r in 0..rank {
                            let mut s = 0.0f32;
                            for j in 0..h { s += dws[c][r * 2 * h + j] * (xv[j] * inv_x) + dws[c][r * 2 * h + h + j] * (mv[j] * inv_m); }
                            hid[r] = s;
                        }
                        for j in 0..h {
                            let f: f32 = (0..rank).map(|r| fws[c][j * rank + r] * hid[r]).sum();
                            let g: f32 = (0..rank).map(|r| gws[c][j * rank + r] * hid[r]).sum();
                            ref_o[t * h + j] = (1.0 - f.tanh()) * xv[j] + g.tanh() * mv[j];
                        }
                    }
                    let d = max_abs_diff(obs[c].as_slice::<f32>(tc * h), &ref_o);
                    assert!(d < 1e-3, "n2_msg_ctrl_f16 count={tc} c={c} diff={d}");
                }
            }
        }
        {
            let (rows, cols) = (36usize, 64usize);
            let w: Vec<f32> = det_vec(rows * cols, 251, 0.3).into_iter().map(|v| f16::from_f32(v).to_f32()).collect();
            let wb = upload_f16(&gpu, &w);
            for &count in &[4usize, 6usize] {
                let x = det_vec(count * cols, 252 + count as u32, 0.5);
                let xb = upload_f32(&gpu, &x);
                let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
                let mut ref_o = vec![0.0f32; count * rows];
                for t in 0..count {
                    for r in 0..rows {
                        ref_o[t * rows + r] = (0..cols).map(|k| w[r * cols + k] * x[t * cols + k]).sum();
                    }
                }
                let mut tape = OpsTape::default();
                tape.n2_dense_f16_gemv(xb.as_buf(), wb.as_buf(), ob.as_buf(), count, rows, cols, false);
                tape.execute(&gpu, &[]).unwrap();
                let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_o);
                assert!(d < 1e-4, "n2_dense_f16_dm4 count={count} diff={d}");
            }
        }
        {
            let (qdim, hdim, count, eps) = (3usize, 64usize, 4usize, 1e-5f32);
            let dim = qdim * hdim;
            let x = det_vec(count * dim, 261, 0.5);
            let gamma = det_vec(dim, 262, 0.3).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
            let sg: Vec<f32> = (0..dim).map(|i| if (i * 17 + 3) % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let qmat = det_vec(qdim * qdim, 263, 0.4);
            let mut ref_n = vec![0.0f32; count * dim];
            let mut ref_r = vec![0.0f32; count * dim];
            for t in 0..count {
                let xt = &x[t * dim..(t + 1) * dim];
                let inv = (xt.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps).sqrt().recip();
                let mut buf = vec![0.0f32; dim];
                for k in 0..dim {
                    ref_n[t * dim + k] = xt[k] * inv * gamma[k];
                    buf[k] = ref_n[t * dim + k] * sg[k];
                }
                for q in 0..qdim {
                    let mut step = 1usize;
                    while step < hdim {
                        let base = q * hdim;
                        for i in (0..hdim).step_by(step * 2) {
                            for j in 0..step {
                                let a = buf[base + i + j]; let b = buf[base + i + j + step];
                                buf[base + i + j] = a + b; buf[base + i + j + step] = a - b;
                            }
                        }
                        step *= 2;
                    }
                }
                let inv_s = (hdim as f32).sqrt().recip();
                for i in 0..qdim {
                    for b in 0..hdim {
                        let mut acc = 0.0f32;
                        for j in 0..qdim { acc += qmat[i * qdim + j] * buf[j * hdim + b]; }
                        ref_r[t * dim + i * hdim + b] = acc * inv_s;
                    }
                }
            }
            let xb = upload_f32(&gpu, &x); let gb = upload_f32(&gpu, &gamma);
            let sb = upload_f32(&gpu, &sg); let qb = upload_f32(&gpu, &qmat);
            let rot_b = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();
            let norm_b = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_rms_rot_q(xb.as_buf(), gb.as_buf(), sb.as_buf(), qb.as_buf(), rot_b.as_buf(), Some(norm_b.as_buf()), count, qdim, hdim, eps);
            tape.execute(&gpu, &[]).unwrap();
            assert!(max_abs_diff(norm_b.as_slice::<f32>(count * dim), &ref_n) < 1e-4, "n2_rms_rot_q norm mismatch");
            assert!(max_abs_diff(rot_b.as_slice::<f32>(count * dim), &ref_r) < 1e-4, "n2_rms_rot_q rot mismatch");
        }
        {
            // Verify fused dn_acc_sconv matches separate dn_acc + short_conv_tree + conv_hist!
            let (n_exp, top_k, hidden, inter, count, rate) = (4usize, 2usize, 64usize, 576usize, 4usize, 4usize);
            let mut dn_pay = Vec::new();
            let mut meta = vec![0u32; n_exp * 4];
            let mut dn_al = Vec::new();
            for e in 0..n_exp {
                meta[e * 4 + 1] = rate as u32;
                meta[e * 4 + 3] = dn_pay.len() as u32;
                let len = hidden * 18 * rate;
                dn_pay.extend((0..len).map(|i| ((i * 53 + e * 29 + 7) & 0xFF) as u8));
                dn_al.extend(det_vec(hidden, 270 + e as u32, 0.04).into_iter().map(|v| f16::from_f32(v.abs() + 0.01).to_f32()));
            }
            let mr = det_vec(count * top_k * inter, 281, 0.25);
            let top_ids: Vec<u32> = (0..count * top_k).map(|s| ((s * 3 + 1) % n_exp) as u32).collect();
            let top_wts: Vec<f32> = (0..count * top_k).map(|s| 0.4 + 0.1 * (s as f32)).collect();
            let cw = det_vec(hidden * 4, 282, 0.2);
            let cs_init = det_vec(3 * hidden, 283, 0.3);
            let resid = det_vec(count * hidden, 284, 0.4);
            let inv_s = 5.0f32.sqrt().recip();

            let mrb = upload_f32(&gpu, &mr); let tidb = upload_u32(&gpu, &top_ids); let twtb = upload_f32(&gpu, &top_wts);
            let dpb = upload_u8(&gpu, &dn_pay); let dab = upload_f16(&gpu, &dn_al); let mb = upload_u32(&gpu, &meta);
            let cwb = upload_f32(&gpu, &cw); let resb = upload_f32(&gpu, &resid);

            let cs1 = upload_f32(&gpu, &cs_init);
            let ch1 = OpsBuffer::new(&gpu, (3 + count) * hidden * 4, true).unwrap();
            let tmp = OpsBuffer::new(&gpu, count * hidden * 4, false).unwrap();
            let out1 = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            let mut t1 = OpsTape::default();
            t1.n2_moe_trellis_dn_acc(mrb.as_buf(), tidb.as_buf(), twtb.as_buf(), dpb.as_buf(), dab.as_buf(), mb.as_buf(), lut_b.as_buf(), tmp.as_buf(), count, top_k, hidden, inter);
            t1.short_conv_tree(tmp.as_buf(), cwb.as_buf(), cs1.as_buf(), Some(resb.as_buf()), out1.as_buf(), Some(ch1.as_buf()), None, count, hidden, inv_s);
            t1.execute(&gpu, &[]).unwrap();

            let cs2 = upload_f32(&gpu, &cs_init);
            let ch2 = OpsBuffer::new(&gpu, (3 + count) * hidden * 4, true).unwrap();
            let out2 = OpsBuffer::new(&gpu, count * hidden * 4, true).unwrap();
            let mut t2 = OpsTape::default();
            t2.n2_moe_trellis_dn_acc_sconv(mrb.as_buf(), tidb.as_buf(), twtb.as_buf(), dpb.as_buf(), dab.as_buf(), mb.as_buf(), lut_b.as_buf(), cwb.as_buf(), cs2.as_buf(), Some(resb.as_buf()), Some(ch2.as_buf()), out2.as_buf(), count, top_k, hidden, inter, inv_s);
            t2.execute(&gpu, &[]).unwrap();

            assert!(max_abs_diff(out1.as_slice::<f32>(count * hidden), out2.as_slice::<f32>(count * hidden)) < 1e-5, "dn_acc_sconv out mismatch");
            assert!(max_abs_diff(cs1.as_slice::<f32>(3 * hidden), cs2.as_slice::<f32>(3 * hidden)) < 1e-5, "dn_acc_sconv state mismatch");
            assert!(max_abs_diff(ch1.as_slice::<f32>((3 + count) * hidden), ch2.as_slice::<f32>((3 + count) * hidden)) < 1e-5, "dn_acc_sconv hist mismatch");
        }

        // 11. Wave 2B: ops_n2_dense_f16_gemm (count=20, non-mult-32), ops_n2_draft_argmax, ops_n2_draft_embed_norm (tiers 0/1/3).
        {
            let (rows, cols, count) = (45usize, 128usize, 20usize);
            let x = det_vec(count * cols, 291, 0.3);
            let w: Vec<f32> = det_vec(rows * cols, 292, 0.25).into_iter().map(|v| f16::from_f32(v).to_f32()).collect();
            let mut ref_o = vec![0.0f32; count * rows];
            for t in 0..count {
                for r in 0..rows {
                    ref_o[t * rows + r] = (0..cols).map(|k| x[t * cols + k] * w[r * cols + k]).sum();
                }
            }
            let xb = upload_f32(&gpu, &x); let wb = upload_f16(&gpu, &w);
            let ob = OpsBuffer::new(&gpu, count * rows * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_dense_f16_gemv(xb.as_buf(), wb.as_buf(), ob.as_buf(), count, rows, cols, false);
            tape.execute(&gpu, &[]).unwrap();
            let d = max_abs_diff(ob.as_slice::<f32>(count * rows), &ref_o);
            assert!(d < 5e-3, "n2_dense_f16_gemm diff={d}");
        }
        {
            let nv = 2048usize;
            let mut logits = det_vec(nv, 301, 4.0);
            logits[777] = 9.5;
            logits[999] = 9.5; // tie -> lowest index 777 must win!
            let vids: Vec<u32> = (0..nv as u32).map(|i| i * 3 + 11).collect();
            let lb = upload_f32(&gpu, &logits); let vb = upload_u32(&gpu, &vids);
            let out_t = OpsBuffer::new(&gpu, 16 * 4, true).unwrap();
            let out_p = OpsBuffer::new(&gpu, 16 * 4, true).unwrap();
            let mut tape = OpsTape::default();
            tape.n2_draft_argmax(lb.as_buf(), vb.as_buf(), out_t.as_buf(), Some(out_p.as_buf()), nv, 2);
            tape.execute(&gpu, &[]).unwrap();
            assert_eq!(out_t.as_slice::<u32>(16)[2], vids[777], "n2_draft_argmax tie-break");
            let max_l = 9.5f32;
            let sum_e: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
            let ref_p = 1.0 / sum_e;
            assert!((out_p.as_slice::<f32>(16)[2] - ref_p).abs() < 1e-4, "n2_draft_argmax prob mismatch");
        }
        {
            let (qdim, hdim, eps) = (9usize, 128usize, 1e-5f32);
            let h = qdim * hdim;
            let ng = h / 128;
            let tier_of: Vec<u8> = vec![0, 1, 3];
            let row_of: Vec<u32> = vec![0, 0, 0];
            let mut q4_q = vec![0u8; h / 2];
            for (i, b) in q4_q.iter_mut().enumerate() { *b = ((i * 37 + 19) & 0xFF) as u8; }
            let q4_sc: Vec<f32> = det_vec(ng, 311, 0.2).into_iter().map(|v| f16::from_f32(v.abs() + 0.05).to_f32()).collect();
            let mut q3_q = vec![0u8; h * 3 / 8];
            for (i, b) in q3_q.iter_mut().enumerate() { *b = ((i * 53 + 7) & 0xFF) as u8; }
            let q3_sc: Vec<f32> = det_vec(ng, 312, 0.2).into_iter().map(|v| f16::from_f32(v.abs() + 0.05).to_f32()).collect();
            let t0_w = det_vec(h, 313, 0.5);
            let esg: Vec<f32> = (0..h).map(|i| if (i * 11 + 5) % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let eq = det_vec(qdim * qdim, 314, 0.35);
            let en = det_vec(h, 315, 0.2).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
            let sb = det_vec(h, 316, 0.1);
            let rc = det_vec(h, 317, 0.1);

            let unrot_cpu = |raw: &[f32]| -> Vec<f32> {
                let mut y = vec![0.0f32; h];
                for j in 0..qdim {
                    for b in 0..hdim {
                        y[j * hdim + b] = (0..qdim).map(|i| eq[i * qdim + j] * raw[i * hdim + b]).sum();
                    }
                }
                for j in 0..qdim {
                    let sl = &mut y[j * hdim..(j + 1) * hdim];
                    let mut st = 1usize;
                    while st < hdim {
                        for i in (0..hdim).step_by(st * 2) {
                            for k in 0..st {
                                let a = sl[i + k]; let b = sl[i + k + st];
                                sl[i + k] = a + b; sl[i + k + st] = a - b;
                            }
                        }
                        st *= 2;
                    }
                    let inv = (hdim as f32).sqrt().recip();
                    for v in sl.iter_mut() { *v *= inv; }
                }
                for k in 0..h { y[k] *= esg[k]; }
                y
            };

            let b_tok = upload_u32(&gpu, &[0, 1, 2]);
            let b_tier = upload_u8(&gpu, &tier_of);
            let b_row = upload_u32(&gpu, &row_of);
            let b_q4q = upload_u8(&gpu, &q4_q); let b_q4s = upload_f16(&gpu, &q4_sc);
            let b_q3q = upload_u8(&gpu, &q3_q); let b_q3s = upload_f16(&gpu, &q3_sc);
            let b_t0 = upload_f32(&gpu, &t0_w);
            let b_esg = upload_f32(&gpu, &esg); let b_eq = upload_f32(&gpu, &eq);
            let b_en = upload_f32(&gpu, &en); let b_sb = upload_f32(&gpu, &sb);
            let b_rc = upload_f32(&gpu, &rc);
            let b_hc = OpsBuffer::new(&gpu, h * 4, true).unwrap();

            for &(tok, use_imm) in &[(0u32, true), (1u32, false), (2u32, false)] {
                let mut tape = OpsTape::default();
                tape.n2_draft_embed_norm(
                    b_tok.as_buf(), b_tier.as_buf(), b_row.as_buf(),
                    b_q4q.as_buf(), b_q4s.as_buf(), b_q3q.as_buf(), b_q3s.as_buf(), b_t0.as_buf(),
                    b_esg.as_buf(), b_eq.as_buf(), b_en.as_buf(), b_sb.as_buf(),
                    b_rc.as_buf(), b_hc.as_buf(),
                    h, tok as usize, tok, use_imm, eps,
                );
                tape.execute(&gpu, &[]).unwrap();
                let raw = match tok {
                    0 => {
                        let mut v = vec![0.0f32; h];
                        for k in 0..h {
                            let b = q4_q[k / 2];
                            let nib = if k & 1 == 0 { b & 15 } else { b >> 4 };
                            v[k] = NF4[nib as usize] * q4_sc[k / 128];
                        }
                        unrot_cpu(&v)
                    }
                    1 => {
                        let mut v = vec![0.0f32; h];
                        for k in 0..h {
                            let bp = k * 3; let bi = bp >> 3; let sh = bp & 7;
                            let w = (q3_q[bi] as u32) | (q3_q.get(bi + 1).copied().unwrap_or(0) as u32) << 8;
                            v[k] = NF3[((w >> sh) & 7) as usize] * q3_sc[k / 128];
                        }
                        unrot_cpu(&v)
                    }
                    _ => t0_w.clone(),
                };
                let inv = (raw.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt().recip();
                let ref_h: Vec<f32> = (0..h).map(|k| raw[k] * inv * en[k] + sb[k] + rc[k]).collect();
                let d = max_abs_diff(b_hc.as_slice::<f32>(h), &ref_h);
                assert!(d < 1e-4, "n2_draft_embed_norm tier_tok={tok} imm={use_imm} diff={d}");
            }
        }
    }

    #[test]
    fn ops_qk_norm_rope_ex_weightless_nope_and_tree_rope() {
        let gpu = Linear::new().unwrap();
        let (count, n_heads, hd, base_pos, eps) = (4usize, 3usize, 128usize, 17usize, 1e-5f32);
        let total = count * n_heads * hd;
        let x: Vec<f32> = (0..total).map(|i| (i as f32 * 0.37).sin() * 2.1).collect();

        // 1) Weightless NoPE (rope_theta = 0.0)
        let b_nope = upload_f32(&gpu, &x);
        let mut tape = OpsTape::default();
        tape.qk_norm_rope_ex(b_nope.as_buf(), None, true, None, count, n_heads, hd, base_pos, eps, 0.0);
        tape.execute(&gpu, &[]).unwrap();
        let got_nope = b_nope.as_slice::<f32>(total);
        for t in 0..count {
            for h in 0..n_heads {
                let off = (t * n_heads + h) * hd;
                let sq: f64 = x[off..off + hd].iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = (sq / hd as f64 + eps as f64).sqrt().recip();
                for d in 0..hd {
                    let want = (x[off + d] as f64 * inv) as f32;
                    let diff = (got_nope[off + d] - want).abs();
                    assert!(diff < 1e-5, "nope t={t} h={h} d={d} diff={diff}");
                }
            }
        }

        // 2) Weightless RoPE with tree_meta depths [0, 1, 1, 2]
        let theta = 500_000.0f32;
        let mut meta = OpsTreeMeta {
            tree_mode: 1,
            parents: [-1; 16],
            depths: [0; 16],
            anc_mask: [0; 16],
        };
        meta.parents[1] = 0; meta.depths[1] = 1;
        meta.parents[2] = 0; meta.depths[2] = 1;
        meta.parents[3] = 1; meta.depths[3] = 2;
        let mut b_meta = OpsBuffer::new(&gpu, std::mem::size_of::<OpsTreeMeta>(), true).unwrap();
        b_meta.as_mut_slice::<OpsTreeMeta>(1)[0] = meta;
        let b_rope = upload_f32(&gpu, &x);
        tape.clear();
        tape.qk_norm_rope_ex(
            b_rope.as_buf(),
            None,
            true,
            Some(b_meta.as_buf()),
            count,
            n_heads,
            hd,
            base_pos,
            eps,
            theta,
        );
        tape.execute(&gpu, &[]).unwrap();
        let got_rope = b_rope.as_slice::<f32>(total);
        let half = hd / 2;
        #[expect(clippy::needless_range_loop)]
        for t in 0..count {
            let pos = (base_pos + meta.depths[t] as usize) as f64;
            for h in 0..n_heads {
                let off = (t * n_heads + h) * hd;
                let sq: f64 = x[off..off + hd].iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = (sq / hd as f64 + eps as f64).sqrt().recip();
                for d in 0..half {
                    let a = x[off + d] as f64 * inv;
                    let b = x[off + half + d] as f64 * inv;
                    let ang = pos * (theta as f64).powf(-(d as f64) * 2.0 / hd as f64);
                    let (s, c) = ang.sin_cos();
                    let w0 = (a * c - b * s) as f32;
                    let w1 = (b * c + a * s) as f32;
                    assert!((got_rope[off + d] - w0).abs() < 1e-5, "rope lo t={t} h={h} d={d}");
                    assert!((got_rope[off + half + d] - w1).abs() < 1e-5, "rope hi t={t} h={h} d={d}");
                }
            }
        }
    }

    #[test]
    fn ops_lm_head_greedy_and_batch_hyb_cols6656_parity() {
        let gpu = Linear::new().unwrap();
        let cols = 6656usize;
        let vocab = 1024usize;
        let g = cols / 64;
        let count = 16usize;

        // Build deterministic 4-bit affine g64 BF16 weight matrix [vocab, cols].
        let mut codes = vec![0u8; vocab * (cols / 2)];
        let mut scales = vec![0u8; vocab * g * 2];
        let mut biases = vec![0u8; vocab * g * 2];
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits(u32::from(u) << 16) };
        for r in 0..vocab {
            for gr in 0..g {
                let su = f32_to_bf16(0.01 + ((r * 7 + gr * 13) % 17) as f32 * 0.002);
                let bu = f32_to_bf16(-0.08 + ((r * 3 + gr * 5) % 11) as f32 * 0.005);
                let si = (r * g + gr) * 2;
                scales[si..si + 2].copy_from_slice(&su.to_le_bytes());
                biases[si..si + 2].copy_from_slice(&bu.to_le_bytes());
            }
            for b in 0..(cols / 2) {
                let lo = ((r * 31 + b * 17) % 16) as u8;
                let hi = ((r * 19 + b * 23 + 5) % 16) as u8;
                codes[r * (cols / 2) + b] = lo | (hi << 4);
            }
        }
        let aff = crate::linear::Affine {
            bits: 4,
            group: 64,
            dtype: safetensors::Dtype::BF16,
            scales: &scales,
            biases: &biases,
        };
        let packed = gpu.pack(cols, &codes, Some(aff), 64 << 20).unwrap();
        let mat = crate::checkpoint::Matrix {
            width: cols,
            rows: vocab,
            dtype: safetensors::Dtype::U32,
            data: &codes,
            affine: Some(aff),
            quant: None,
            native_quant: None,
            packed: Some(&packed),
        };
        let proj = NativeProjection::matrix(&mat).unwrap();

        let mut x = vec![0.0f32; count * cols];
        for t in 0..count {
            for c in 0..cols {
                x[t * cols + c] = (((t * 131 + c * 17) as f32) * 0.013).sin() * 0.5;
            }
        }
        let b_x = upload_f32(&gpu, &x);
        let b_xh = OpsBuffer::new(&gpu, count * cols * 2, false).unwrap();
        let b_xs = OpsBuffer::new(&gpu, count * g * 4, false).unwrap();
        let n_tiles = vocab.div_ceil(512);
        let b_wids = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
        let b_wvals = OpsBuffer::new(&gpu, count * n_tiles * 4, true).unwrap();
        let b_lg = OpsBuffer::new(&gpu, vocab.max(cols) * 4, true).unwrap();
        let softcap = 20.0f32;

        // CPU oracle for all 16 tokens
        let mut oracle_ids = vec![0u32; count];
        let mut oracle_vals = vec![0.0f32; count];
        for t in 0..count {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for r in 0..vocab {
                let mut acc = 0.0f64;
                for gr in 0..g {
                    let si = (r * g + gr) * 2;
                    let sc = bf16_to_f32(u16::from_le_bytes([scales[si], scales[si + 1]])) as f64;
                    let bi = bf16_to_f32(u16::from_le_bytes([biases[si], biases[si + 1]])) as f64;
                    let base = r * (cols / 2) + gr * 32;
                    let mut gs = 0.0f64;
                    for i in 0..32 {
                        let byte = codes[base + i];
                        let w0 = (byte & 15) as f64 * sc + bi;
                        let w1 = (byte >> 4) as f64 * sc + bi;
                        gs += w0 * xt[gr * 64 + 2 * i] as f64 + w1 * xt[gr * 64 + 2 * i + 1] as f64;
                    }
                    acc += gs;
                }
                let mut v = acc as f32;
                if softcap > 0.0 {
                    v = (v / softcap).clamp(-20.0, 20.0).tanh() * softcap;
                }
                if v > best_v || (v == best_v && (r as u32) < best_i) {
                    best_v = v;
                    best_i = r as u32;
                }
            }
            oracle_ids[t] = best_i;
            oracle_vals[t] = best_v;
        }

        // 1) Test lm_head_greedy (M=1, cols=6656)
        let mut tape = OpsTape::default();
        tape.lm_head_greedy(
            proj,
            b_x.as_buf(),
            b_wids.as_buf(),
            b_wvals.as_buf(),
            b_lg.as_buf(),
            vocab,
            vocab,
            softcap,
        );
        tape.execute(&gpu, &[]).unwrap();
        let wids1 = b_wids.as_slice::<u32>(n_tiles);
        let wvals1 = b_wvals.as_slice::<f32>(n_tiles);
        let (mut bv1, mut bi1) = (f32::NEG_INFINITY, 0u32);
        for (&id, &v) in wids1.iter().zip(wvals1.iter()) {
            if v > bv1 || (v == bv1 && id < bi1) { bv1 = v; bi1 = id; }
        }
        assert_eq!(bi1, oracle_ids[0], "lm_head_greedy id mismatch: got {bi1} ({bv1}) vs {} ({})", oracle_ids[0], oracle_vals[0]);
        assert!((bv1 - oracle_vals[0]).abs() < 1e-2, "lm_head_greedy val diff={}", (bv1 - oracle_vals[0]).abs());

        // 2) Test lm_head_batch (M=16, cols=6656)
        tape.clear();
        tape.lm_head_batch(
            proj,
            b_x.as_buf(),
            b_xh.as_buf(),
            b_xs.as_buf(),
            Some(b_wids.as_buf()),
            Some(b_wvals.as_buf()),
            None,
            b_lg.as_buf(),
            count,
            cols,
            vocab,
            vocab,
            false,
            softcap,
            n_tiles,
        );
        tape.execute(&gpu, &[]).unwrap();
        let wids = b_wids.as_slice::<u32>(count * n_tiles);
        let wvals = b_wvals.as_slice::<f32>(count * n_tiles);
        for t in 0..count {
            let (mut bv, mut bi) = (f32::NEG_INFINITY, 0u32);
            for (&id, &v) in wids[t * n_tiles..(t + 1) * n_tiles].iter().zip(wvals[t * n_tiles..(t + 1) * n_tiles].iter()) {
                if v > bv || (v == bv && id < bi) { bv = v; bi = id; }
            }
            assert_eq!(bi, oracle_ids[t], "lm_head_batch t={t} id mismatch: got {bi} ({bv}) vs {} ({})", oracle_ids[t], oracle_vals[t]);
            assert!((bv - oracle_vals[t]).abs() < 2e-2, "lm_head_batch t={t} val diff={}", (bv - oracle_vals[t]).abs());
        }
    }

    #[test]
    fn ops_affine4_multi_sgm_and_head_parity() {
        let Ok(gpu) = crate::linear::Linear::new() else { return };
        let cols = 6656usize;
        let rows = 530usize; // intentionally not a multiple of 32 or 64
        let g = cols / 64;
        let f32_to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            let round = 0x7fffu32 + ((b >> 16) & 1);
            (b.wrapping_add(round) >> 16) as u16
        };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let mut codes = vec![0u8; rows * (cols / 2)];
        let mut scales = vec![0u8; rows * g * 2];
        let mut biases = vec![0u8; rows * g * 2];
        for r in 0..rows {
            for gr in 0..g {
                let sc = f32_to_bf16(0.015 + ((r * 13 + gr * 7) % 23) as f32 * 0.002);
                let bi = f32_to_bf16(-0.18 + ((r * 5 + gr * 11) % 19) as f32 * 0.018);
                let off = (r * g + gr) * 2;
                scales[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                biases[off..off + 2].copy_from_slice(&bi.to_le_bytes());
                let cbase = r * (cols / 2) + gr * 32;
                for i in 0..32 {
                    let lo = ((r * 3 + gr * 5 + i * 7) & 15) as u8;
                    let hi = ((r * 11 + gr * 2 + i * 13) & 15) as u8;
                    codes[cbase + i] = lo | (hi << 4);
                }
            }
        }
        let aff = crate::linear::Affine {
            bits: 4, group: 64, dtype: safetensors::Dtype::BF16, scales: &scales, biases: &biases,
        };
        let packed = gpu.pack(cols, &codes, Some(aff), 64 << 20).unwrap();
        let mat = crate::checkpoint::Matrix {
            width: cols, rows, dtype: safetensors::Dtype::U32, data: &codes,
            affine: Some(aff), quant: None, native_quant: None, packed: Some(&packed),
        };
        let proj = NativeProjection::matrix(&mat).unwrap();

        let max_m = 16usize;
        let mut x = vec![0.0f32; max_m * cols];
        for t in 0..max_m {
            for c in 0..cols {
                x[t * cols + c] = (((t * 173 + c * 29) as f32) * 0.011).cos() * 0.45;
            }
        }
        let mut oracle = vec![0.0f32; max_m * rows];
        for t in 0..max_m {
            let xt = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for gr in 0..g {
                    let si = (r * g + gr) * 2;
                    let sc = bf16_to_f32(u16::from_le_bytes([scales[si], scales[si + 1]])) as f64;
                    let bi = bf16_to_f32(u16::from_le_bytes([biases[si], biases[si + 1]])) as f64;
                    let base = r * (cols / 2) + gr * 32;
                    for i in 0..32 {
                        let byte = codes[base + i];
                        let w0 = (byte & 15) as f64 * sc + bi;
                        let w1 = (byte >> 4) as f64 * sc + bi;
                        acc += w0 * xt[gr * 64 + 2 * i] as f64 + w1 * xt[gr * 64 + 2 * i + 1] as f64;
                    }
                }
                oracle[t * rows + r] = acc as f32;
            }
        }

        let b_x = upload_f32(&gpu, &x);
        let b_xh = OpsBuffer::new(&gpu, max_m * cols * 2, false).unwrap();
        let b_xs = OpsBuffer::new(&gpu, max_m * g * 4, false).unwrap();
        let b_y0 = OpsBuffer::new(&gpu, max_m * rows * 4, true).unwrap();
        let b_y1 = OpsBuffer::new(&gpu, max_m * rows * 4, true).unwrap();
        let n_tiles = rows.div_ceil(512);
        let b_wids = OpsBuffer::new(&gpu, max_m * n_tiles * 4, true).unwrap();
        let b_wvals = OpsBuffer::new(&gpu, max_m * n_tiles * 4, true).unwrap();
        let b_lg = OpsBuffer::new(&gpu, rows.max(cols) * 4, true).unwrap();

        for &m in &[2usize, 4, 8, 9, 13, 16] {
            let mut tape = OpsTape::default();
            tape.project_multi(
                &[(proj, b_y0.as_buf()), (proj, b_y1.as_buf())],
                b_x.as_buf(),
                b_xh.as_buf(),
                b_xs.as_buf(),
                m,
                false,
            );
            tape.execute(&gpu, &[]).unwrap();
            let got0 = b_y0.as_slice::<f32>(m * rows);
            let got1 = b_y1.as_slice::<f32>(m * rows);
            let d0 = max_abs_diff(got0, &oracle[..m * rows]);
            let d1 = max_abs_diff(got1, &oracle[..m * rows]);
            assert!(d0 < 3e-2, "sgm project_multi m={m} proj0 max_diff={d0}");
            assert!(d1 < 3e-2, "sgm project_multi m={m} proj1 max_diff={d1}");

            tape.clear();
            tape.lm_head_batch(
                proj,
                b_x.as_buf(),
                b_xh.as_buf(),
                b_xs.as_buf(),
                Some(b_wids.as_buf()),
                Some(b_wvals.as_buf()),
                None,
                b_lg.as_buf(),
                m,
                cols,
                rows,
                rows,
                false,
                20.0,
                n_tiles,
            );
            tape.execute(&gpu, &[]).unwrap();
            let wids = b_wids.as_slice::<u32>(m * n_tiles);
            let wvals = b_wvals.as_slice::<f32>(m * n_tiles);
            for t in 0..m {
                let (mut ov, mut oi) = (f32::NEG_INFINITY, 0u32);
                for r in 0..rows {
                    let v = (oracle[t * rows + r] / 20.0).clamp(-20.0, 20.0).tanh() * 20.0;
                    if v > ov || (v == ov && (r as u32) < oi) { ov = v; oi = r as u32; }
                }
                let (mut bv, mut bi) = (f32::NEG_INFINITY, 0u32);
                for (&id, &v) in wids[t * n_tiles..(t + 1) * n_tiles].iter().zip(wvals[t * n_tiles..(t + 1) * n_tiles].iter()) {
                    if v > bv || (v == bv && id < bi) { bv = v; bi = id; }
                }
                assert_eq!(bi, oi, "sgm lm_head_batch m={m} t={t} id got {bi} ({bv}) vs {oi} ({ov})");
                assert!((bv - ov).abs() < 2e-2, "sgm lm_head_batch m={m} t={t} val diff={}", (bv - ov).abs());
            }
        }
    }

    #[test]
    fn ops_norm_resid_norm_parity() {
        let Ok(gpu) = crate::linear::Linear::new() else { return };
        for &(count, dim, has_next) in &[(1usize, 6656usize, true), (8, 6656, true), (5, 259, false)] {
            let branch: Vec<f32> = (0..count * dim).map(|i| (i as f32 * 0.13).sin() * 0.7).collect();
            let resid0: Vec<f32> = (0..count * dim).map(|i| (i as f32 * 0.07).cos() * 0.5).collect();
            let w_post: Vec<f32> = (0..dim).map(|i| 0.8 + ((i % 17) as f32) * 0.03).collect();
            let w_pre: Vec<f32> = (0..dim).map(|i| 0.6 + ((i % 13) as f32) * 0.04).collect();
            let (post_eps, pre_eps) = (1e-8f32, 1e-5f32);

            let b_br = upload_f32(&gpu, &branch);
            let b_r = upload_f32(&gpu, &resid0);
            let b_wp = upload_f32(&gpu, &w_post);
            let b_wn = upload_f32(&gpu, &w_pre);
            let b_out = OpsBuffer::new(&gpu, count * dim * 4, true).unwrap();

            let mut tape = OpsTape::default();
            tape.norm_resid_norm(
                b_br.as_buf(),
                b_r.as_buf(),
                b_wp.as_buf(),
                has_next.then_some(b_wn.as_buf()),
                has_next.then_some(b_out.as_buf()),
                count,
                dim,
                post_eps,
                pre_eps,
            );
            tape.execute(&gpu, &[]).unwrap();

            let mut ref_r = resid0.clone();
            let mut ref_o = vec![0.0f32; count * dim];
            for t in 0..count {
                let off = t * dim;
                let s_b: f32 = branch[off..off + dim].iter().map(|v| v * v).sum();
                let inv_b = 1.0 / (s_b / dim as f32 + post_eps).sqrt();
                for i in 0..dim {
                    ref_r[off + i] += branch[off + i] * inv_b * w_post[i];
                }
                if has_next {
                    let s_h: f32 = ref_r[off..off + dim].iter().map(|v| v * v).sum();
                    let inv_h = 1.0 / (s_h / dim as f32 + pre_eps).sqrt();
                    for i in 0..dim {
                        ref_o[off + i] = ref_r[off + i] * inv_h * w_pre[i];
                    }
                }
            }
            let dr = max_abs_diff(b_r.as_slice::<f32>(count * dim), &ref_r);
            assert!(dr < 1e-5, "norm_resid_norm resid diff={dr} (c={count} d={dim} next={has_next})");
            if has_next {
                let do_ = max_abs_diff(b_out.as_slice::<f32>(count * dim), &ref_o);
                assert!(do_ < 1e-5, "norm_resid_norm out diff={do_} (c={count} d={dim})");
            }
        }
    }
}
