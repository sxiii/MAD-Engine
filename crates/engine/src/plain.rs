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
    pad: u32,
}
unsafe impl Args for NormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddArgs {
    a: u64,
    b: u64,
    y: u64,
    pad: u32,
    pad2: u32,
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
        r.dispatch(
            &self.norm,
            [1, 1, 1],
            &NormArgs {
                x,
                gamma,
                y,
                eps,
                pad: 0,
            },
        );
    }

    /// `y` [2048] = `a` [2048] + `b` [2048]. Ends with the `y` write.
    pub fn record_add(&self, r: &mut Recorder<'_>, a: u64, b: u64, y: u64) {
        r.dispatch(
            &self.add,
            [1, 1, 1],
            &AddArgs {
                a,
                b,
                y,
                pad: 0,
                pad2: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.norm);
        gpu.destroy_kernel(self.add);
    }
}
