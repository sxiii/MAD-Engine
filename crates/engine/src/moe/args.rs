//! The push-constant wire structs between the host and the routed-MoE kernels
//! (TODO 4.8): one per dispatch, mirroring the shader's block byte for byte.
//! Kept apart from [`super`] so that file stays within its line budget.

use gpu::Args;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RouteArgs {
    pub(crate) logits: u64,
    pub(crate) ids: u64,
    pub(crate) wts: u64,
    pub(crate) k: u32,
}
unsafe impl Args for RouteArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SwigluArgs {
    pub(crate) g: u64,
    pub(crate) u: u64,
    pub(crate) h: u64,
    pub(crate) n: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) ys: u64,
    pub(crate) wts: u64,
    pub(crate) sh: u64,
    pub(crate) sg: u64,
    pub(crate) out: u64,
    pub(crate) sg_stride: u32,
    pub(crate) pad: u32,
    /// u32 per slot: its row in `ys`, or 0 = in place.
    pub(crate) map: u64,
}
unsafe impl Args for CombineArgs {}
