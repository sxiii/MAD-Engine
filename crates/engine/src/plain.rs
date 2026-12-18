//! The plain-residual kernels of the `qwen35moe` path (TODO QM3): where `qwen4exp` folds a
//! hyper-connection mixer into every residual write, this architecture just normalizes the first
//! 2048 columns of the residual and adds the sublayer output to it. The residual buffers stay
//! 8192 wide; only the first stream is ever live.

use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

#[repr(C)]
#[derive(Clone, Copy)]
struct NormArgs {
    x: u64,
    gamma: u64,
    y: u64,
    eps: f32,
    /// Floats between columns of `x` and of `y` (grid y = column; the step's single column ignores them).
    sx: u32,
    sy: u32,
    pad: u32,
}
unsafe impl Args for NormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddArgs {
    a: u64,
    b: u64,
    y: u64,
    /// Floats between columns of `a`, `b` and `y` (grid y = column, as in [`NormArgs`]).
    sa: u32,
    sb: u32,
    sy: u32,
    pad: u32,
}
unsafe impl Args for AddArgs {}

pub struct Plain {
    norm: Kernel,
    add: Kernel,
}

impl Plain {
    pub fn new(gpu: &Gpu) -> Result<Plain> {
        Ok(Plain {
            norm: gpu.kernel("res_norm", kernels::RES_NORM, 32, &[])?,
            add: gpu.kernel("res_add", kernels::RES_ADD, 32, &[])?,
        })
    }

    /// `y` [2048] = rms_norm(`x` [2048]) · `gamma`. Ends with the `y` write.
    pub fn record_norm(&self, r: &mut Recorder<'_>, x: u64, gamma: u64, y: u64, eps: f32) {
        self.record_norm_cols(r, x, gamma, y, 2048, 2048, eps, 1);
    }

    /// `y` [cols][2048] = rms_norm(`x` [cols][`sx`]) · `gamma` (a prefill chunk, TODO QM3): the 2048
    /// live values stand at the front of every column of the 8192-wide residual.
    #[allow(clippy::too_many_arguments)] // one address and one stride per buffer
    pub fn record_norm_cols(
        &self,
        r: &mut Recorder<'_>,
        x: u64,
        gamma: u64,
        y: u64,
        sx: u32,
        sy: u32,
        eps: f32,
        cols: u32,
    ) {
        r.dispatch(
            &self.norm,
            [1, cols, 1],
            &NormArgs {
                x,
                gamma,
                y,
                eps,
                sx,
                sy,
                pad: 0,
            },
        );
    }

    /// `y` [2048] = `a` [2048] + `b` [2048]. Ends with the `y` write.
    pub fn record_add(&self, r: &mut Recorder<'_>, a: u64, b: u64, y: u64) {
        self.record_add_cols(r, a, b, y, 2048, 2048, 2048, 1);
    }

    /// [`Plain::record_add`] for `cols` columns with their own strides (a prefill chunk, TODO QM3).
    #[allow(clippy::too_many_arguments)] // one address and one stride per buffer
    pub fn record_add_cols(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        b: u64,
        y: u64,
        sa: u32,
        sb: u32,
        sy: u32,
        cols: u32,
    ) {
        r.dispatch(
            &self.add,
            [1, cols, 1],
            &AddArgs {
                a,
                b,
                y,
                sa,
                sb,
                sy,
                pad: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.norm);
        gpu.destroy_kernel(self.add);
    }
}
