//! Plain-step decode for Muse Glimmer 1.5-30B (`muse-glimmer`, MG3): one token through the
//! full 52-layer attention-only stack, snapshot-gated against the `crates/reference` CPU
//! reference (`tests/glimmer_step.rs`). No speculation, no window — the verify window is MG4.
//!
//! Layout per token: Q4_K embedding → unit-weight RMS norm (gamma = ones) → per layer:
//! norm → Q/K/V/gate matvecs → QK-norm (+ NORM RoPE on local layers only) → single-token
//! causal attention over the F32 K/V cache (last 2048 cells on local layers, full context on
//! global) with a sigmoid gate → post-norm on the branch output → residual add → SwiGLU FFN
//! → post-norm → residual add. Head: norm → matvec → logit scale + tanh softcap.
//! Semantics follow `llama.cpp`'s `muse-glimmer.cpp` and `crates/reference/src/glimmer.rs`.
//! Weights come from [`crate::weights::load`] (architecture-agnostic); the geometry and
//! epsilons come from [`model::Config`] of the same file.

use crate::matvec::MatVec;
use crate::plain::Plain;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Heap, Kernel, Recorder, Result, kernels};

const D: u32 = 6656; // n_embd
const NH: u32 = 32; // n_head
const NKV: u32 = 2; // n_head_kv
const HD: u32 = 128; // head_dim
const KV_DIM: u32 = NKV * HD; // 256
const FFN: u32 = 19_968;
const N_BLOCKS: u32 = D / 256; // 26 Q4_K blocks per embedding row

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedArgs {
    emb: u64,
    res: u64,
    tok: u32,
    pad: u32,
}
unsafe impl Args for EmbedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkArgs {
    x: u64,
    gamma: u64,
    y: u64,
    pos: u32,
    base: f32,
    do_rope: u32,
    eps: f32,
    pad: u32,
}
unsafe impl Args for QkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct VcacheArgs {
    src: u64,
    dst: u64,
    pos: u32,
    pad: u32,
}
unsafe impl Args for VcacheArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    q: u64,
    gate: u64,
    kc: u64,
    vc: u64,
    o: u64,
    start: u32,
    abs: u32,
    pad2: u32,
    scale: f32,
    pad: u32,
}
unsafe impl Args for AttnArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadArgs {
    x: u64,
    y: u64,
    scale: f32,
    softcap: f32,
    n: u32,
    pad: u32,
}
unsafe impl Args for HeadArgs {}

struct LayerW {
    attn_norm: u64,
    post_attention_norm: u64,
    ffn_norm: u64,
    post_ffw_norm: u64,
    q: u64,
    q_rb: u64,
    k: u64,
    k_rb: u64,
    v: u64,
    v_rb: u64,
    gate: u64,
    gate_rb: u64,
    q_norm: u64,
    k_norm: u64,
    attn_output: u64,
    attn_output_rb: u64,
    ffn_gate: u64,
    ffn_gate_rb: u64,
    ffn_up: u64,
    ffn_up_rb: u64,
    ffn_down: u64,
    ffn_down_rb: u64,
}

pub struct GlimmerStep {
    mv: MatVec,
    plain: Plain,
    embed: Kernel,
    qk: Kernel,
    vcache: Kernel,
    attn: Kernel,
    head: Kernel,
    swiglu: Kernel,
    embed_chunk: Kernel,
    qk_cols: Kernel,
    vcache_cols: Kernel,
    attn_chunk: Kernel,
    layers: Vec<LayerW>,
    emb: u64,
    output_norm: u64,
    output: u64,
    output_rb: u64,
    ones: gpu::Buffer,
    res: gpu::Buffer,
    xn: gpu::Buffer,
    q_raw: gpu::Buffer,
    k_raw: gpu::Buffer,
    v_raw: gpu::Buffer,
    gate: gpu::Buffer,
    q: gpu::Buffer,
    o: gpu::Buffer,
    ffn_g: gpu::Buffer,
    ffn_u: gpu::Buffer,
    ffn_h: gpu::Buffer,
    ffn_out: gpu::Buffer,
    fin: gpu::Buffer,
    logits: gpu::Buffer,
    k_cache: Vec<gpu::Buffer>,
    v_cache: Vec<gpu::Buffer>,
    cap: u32,
    cfg: model::Config,
}

impl GlimmerStep {
    /// `cfg` is the `model::Config` of the same GGUF the device weights were loaded from.
    /// `cap` is the K/V cache capacity in cells (the MG3 tests stay well below it).
    pub fn new(gpu: &Gpu, w: &DeviceWeights, cfg: &model::Config, cap: u32) -> Result<Self> {
        assert_eq!(cfg.arch, model::Arch::MuseGlimmer);
        assert_eq!((cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim), (D as usize, NH as usize, NKV as usize, HD as usize));
        let get = |name: &str| -> &crate::weights::DeviceTensor {
            w.get(name).unwrap_or_else(|| panic!("glimmer: missing {name}"))
        };
        let addr = |name: &str| get(name).addr;
        let rb = |name: &str| get(name).bytes / get(name).dims[1];
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}.");
            let mat = |s: &str| (addr(&format!("{p}{s}")), rb(&format!("{p}{s}")));
            let (q, q_rb) = mat("attn_q.weight");
            let (k, k_rb) = mat("attn_k.weight");
            let (v, v_rb) = mat("attn_v.weight");
            let (gate, gate_rb) = mat("attn_gate.weight");
            let (attn_output, attn_output_rb) = mat("attn_output.weight");
            let (ffn_gate, ffn_gate_rb) = mat("ffn_gate.weight");
            let (ffn_up, ffn_up_rb) = mat("ffn_up.weight");
            let (ffn_down, ffn_down_rb) = mat("ffn_down.weight");
            layers.push(LayerW {
                attn_norm: addr(&format!("{p}attn_norm.weight")),
                post_attention_norm: addr(&format!("{p}post_attention_norm.weight")),
                ffn_norm: addr(&format!("{p}ffn_norm.weight")),
                post_ffw_norm: addr(&format!("{p}post_ffw_norm.weight")),
                q,
                q_rb,
                k,
                k_rb,
                v,
                v_rb,
                gate,
                gate_rb,
                q_norm: addr(&format!("{p}attn_q_norm.weight")),
                k_norm: addr(&format!("{p}attn_k_norm.weight")),
                attn_output,
                attn_output_rb,
                ffn_gate,
                ffn_gate_rb,
                ffn_up,
                ffn_up_rb,
                ffn_down,
                ffn_down_rb,
            });
        }
        let dev = |n: u32| gpu.buffer(Heap::Device, u64::from(n) * 4).unwrap();
        // Host heap: the only heap whose buffer is mapped, so `bytes_mut` can fill it.
        let mut ones = gpu.buffer(Heap::Host, u64::from(D) * 4).unwrap();
        {
            // SAFETY: `ones` is host-visible and mapped, nothing has run yet.
            let ptr = unsafe { ones.bytes_mut() };
            for v in ptr.chunks_exact_mut(4) {
                v.copy_from_slice(&(1.0f32).to_le_bytes());
            }
        }
        let cache_bytes = u64::from(cap) * u64::from(KV_DIM) * 4;
        let mk_cache = |gpu: &Gpu| -> Vec<gpu::Buffer> {
            (0..cfg.n_layer)
                .map(|_| gpu.buffer(Heap::Device, cache_bytes).unwrap())
                .collect()
        };
        Ok(GlimmerStep {
            mv: MatVec::new(gpu)?,
            plain: Plain::new(gpu, 26)?,
            embed: gpu.kernel("glim_embed", kernels::GLIM_EMBED, 32, &[])?,
            qk: gpu.kernel("glim_qk", kernels::GLIM_QK, 32, &[])?,
            vcache: gpu.kernel("glim_vcache", kernels::GLIM_VCACHE, 32, &[])?,
            attn: gpu.kernel("glim_attn", kernels::GLIM_ATTN, 32, &[])?,
            head: gpu.kernel("glim_head", kernels::GLIM_HEAD, 32, &[])?,
            swiglu: gpu.kernel("swiglu", kernels::SWIGLU, 32, &[])?,
            embed_chunk: gpu.kernel("glim_embed_chunk", kernels::GLIM_EMBED_CHUNK, 32, &[])?,
            qk_cols: gpu.kernel("glim_qk_cols", kernels::GLIM_QK_COLS, 32, &[])?,
            vcache_cols: gpu.kernel("glim_vcache_cols", kernels::GLIM_VCACHE_COLS, 32, &[])?,
            attn_chunk: gpu.kernel("glim_attn_chunk", kernels::GLIM_ATTN_CHUNK, 32, &[])?,
            layers,
            emb: addr("token_embd.weight"),
            output_norm: addr("output_norm.weight"),
            output: addr("output.weight"),
            output_rb: rb("output.weight"),
            ones,
            res: dev(D),
            xn: dev(D),
            q_raw: dev(NH * HD),
            k_raw: dev(KV_DIM),
            v_raw: dev(KV_DIM),
            gate: dev(NH * HD),
            q: dev(NH * HD),
            o: dev(NH * HD),
            ffn_g: dev(FFN),
            ffn_u: dev(FFN),
            ffn_h: dev(FFN),
            ffn_out: dev(D),
            fin: dev(D),
            logits: dev(cfg.vocab as u32),
            k_cache: mk_cache(gpu),
            v_cache: mk_cache(gpu),
            cap,
            cfg: cfg.clone(),
        })
    }

    /// `k` is the input length of `x` (the row length of `w`): `D` for the
    /// Q/K/V/gate and FFN gate/up projections, `NH * HD` for `attn_output`,
    /// `FFN` for `ffn_down`. Passing `D` unconditionally reads past `o`
    /// (4096) in `attn_output` — a GPU page fault.
    #[allow(clippy::too_many_arguments)] // a kernel recording call
    fn mat(&self, r: &mut Recorder<'_>, w: u64, rb: u64, k: u32, rows: u32, x: u64, y: u64) {
        self.mv.record(r, GgmlType::Q4_K, w, u64::from(k), rb, rows, x, y);
        // producer/consumer visibility between dispatches in one command buffer
        r.barrier();
    }

    /// Dispatch + barrier: the next dispatch must see this one's writes
    /// (no implicit visibility between dispatches in one command buffer).
    fn dispatch_b<A: Args>(
        &self,
        r: &mut Recorder<'_>,
        k: &Kernel,
        groups: [u32; 3],
        args: &A,
    ) {
        r.dispatch(k, groups, args);
        r.barrier();
    }

    fn norm(&self, r: &mut Recorder<'_>, x: u64, gamma: u64, y: u64, eps: f32) {
        self.plain.record_norm(r, x, gamma, y, eps);
        r.barrier();
    }

    fn add(&self, r: &mut Recorder<'_>, a: u64, b: u64, y: u64) {
        self.plain.record_add(r, a, b, y);
        r.barrier();
    }

    /// Record one plain step for `tok` at absolute position `pos`; returns the logits
    /// buffer address (the caller runs the recording, then downloads `logits`).
    pub fn record_step(&self, r: &mut Recorder<'_>, tok: u32, pos: u32) -> u64 {
        self.record_step_n(r, tok, pos, self.cfg.n_layer)
    }

    /// [`Self::record_step`] with the trunk cut to its first `n_layers` layers (debug
    /// bisection against `reference::glimmer::logits_upto`, MG3); the head still runs.
    pub fn record_step_n(&self, r: &mut Recorder<'_>, tok: u32, pos: u32, n_layers: usize) -> u64 {
        assert!(pos < self.cap, "position {pos} beyond cache capacity {}", self.cap);
        let cfg = &self.cfg;
        // embedding gather + unit-weight RMS norm
        self.dispatch_b(r, &self.embed,
            [N_BLOCKS, 1, 1],
            &EmbedArgs {
                emb: self.emb,
                res: self.res.addr,
                tok,
                pad: 0,
            },
        );
        self.norm(r, self.res.addr, self.ones.addr, self.res.addr, cfg.rms_eps);
        for (il, l) in self.layers.iter().take(n_layers).enumerate() {
            let use_rope = cfg.use_rope(il);
            self.norm(r, self.res.addr, l.attn_norm, self.xn.addr, cfg.rms_eps);
            self.mat(r, l.q, l.q_rb, D, NH * HD, self.xn.addr, self.q_raw.addr);
            self.mat(r, l.k, l.k_rb, D, KV_DIM, self.xn.addr, self.k_raw.addr);
            self.mat(r, l.v, l.v_rb, D, KV_DIM, self.xn.addr, self.v_raw.addr);
            self.mat(r, l.gate, l.gate_rb, D, NH * HD, self.xn.addr, self.gate.addr);
            // V has no norm/RoPE: copy the raw row into the V cache slot at `pos`
            self.dispatch_b(r, &self.vcache,
                [1, 1, 1],
                &VcacheArgs {
                    src: self.v_raw.addr,
                    dst: self.v_cache[il].addr,
                    pos,
                    pad: 0,
                },
            );
            // QK-norm (+ NORM RoPE on local layers); K lands directly in the cache slot
            for (h, (x, gamma, y, grid)) in [
                (self.q_raw.addr, l.q_norm, self.q.addr, NH),
                (
                    self.k_raw.addr,
                    l.k_norm,
                    self.k_cache[il].addr + u64::from(pos) * u64::from(KV_DIM) * 4,
                    NKV,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let _ = h;
                self.dispatch_b(r, &self.qk,
                    [grid, 1, 1],
                    &QkArgs {
                        x,
                        gamma,
                        y,
                        pos,
                        base: cfg.rope_freq_base_swa as f32,
                        do_rope: use_rope as u32,
                        eps: cfg.rms_eps,
                        pad: 0,
                    },
                );
            }
            let window = if cfg.is_swa(il) {
                cfg.sliding_window as u32
            } else {
                u32::MAX
            };
            let start = pos.saturating_sub(window.saturating_sub(1));
            // One dispatch, one workgroup per Q head (kv_head = workgroup / 16);
            // every workgroup writes a disjoint o slice, so no barrier is needed
            // before the attn_output matvec below reads the whole buffer.
            self.dispatch_b(r, &self.attn,
                [NH, 1, 1],
                &AttnArgs {
                    q: self.q.addr,
                    gate: self.gate.addr,
                    kc: self.k_cache[il].addr,
                    vc: self.v_cache[il].addr,
                    o: self.o.addr,
                    start,
                    abs: pos,
                    pad2: 0,
                    scale: 1.0 / (HD as f32).sqrt(),
                    pad: 0,
                },
            );
            self.mat(r, l.attn_output, l.attn_output_rb, NH * HD, D, self.o.addr, self.xn.addr);
            self.norm(r, self.xn.addr, l.post_attention_norm, self.xn.addr, cfg.post_norm_eps);
            self.add(r, self.res.addr, self.xn.addr, self.res.addr);
            // SwiGLU FFN
            self.norm(r, self.res.addr, l.ffn_norm, self.xn.addr, cfg.rms_eps);
            self.mat(r, l.ffn_gate, l.ffn_gate_rb, D, FFN, self.xn.addr, self.ffn_g.addr);
            self.mat(r, l.ffn_up, l.ffn_up_rb, D, FFN, self.xn.addr, self.ffn_u.addr);
            self.dispatch_b(r, &self.swiglu,
                [FFN.div_ceil(256), 1, 1],
                &SwigluArgs {
                    g: self.ffn_g.addr,
                    u: self.ffn_u.addr,
                    h: self.ffn_h.addr,
                    n: FFN,
                    pad: 0,
                },
            );
            self.mat(r, l.ffn_down, l.ffn_down_rb, FFN, D, self.ffn_h.addr, self.ffn_out.addr);
            self.norm(r, self.ffn_out.addr, l.post_ffw_norm, self.xn.addr, cfg.post_norm_eps);
            self.add(r, self.res.addr, self.xn.addr, self.res.addr);
        }
        self.norm(r, self.res.addr, self.output_norm, self.fin.addr, cfg.rms_eps);
        self.mat(r, self.output, self.output_rb, D, cfg.vocab as u32, self.fin.addr, self.logits.addr);
        self.dispatch_b(r, &self.head,
            [(cfg.vocab as u32).div_ceil(256), 1, 1],
            &HeadArgs {
                x: self.logits.addr,
                y: self.logits.addr,
                scale: cfg.logit_scale as f32,
                softcap: cfg.logit_softcap as f32,
                n: cfg.vocab as u32,
                pad: 0,
            },
        );
        self.logits.addr
    }

    /// Debug: dispatch only `glim_head` over `logits` (assumes raw logits are in place).
    pub fn record_head_only(&self, r: &mut Recorder<'_>) {
        self.dispatch_b(r, &self.head,
            [(self.cfg.vocab as u32).div_ceil(256), 1, 1],
            &HeadArgs {
                x: self.logits.addr,
                y: self.logits.addr,
                scale: self.cfg.logit_scale as f32,
                softcap: self.cfg.logit_softcap as f32,
                n: self.cfg.vocab as u32,
                pad: 0,
            },
        );
    }

    /// Debug: head only, from the current `res` (output norm + output matvec + softcap).
    pub fn record_head_from_res(&self, r: &mut Recorder<'_>) {
        self.norm(r, self.res.addr, self.output_norm, self.fin.addr, self.cfg.rms_eps);
        self.mat(
            r,
            self.output,
            self.output_rb,
            D,
            self.cfg.vocab as u32,
            self.fin.addr,
            self.logits.addr,
        );
        self.dispatch_b(r, &self.head,
            [(self.cfg.vocab as u32).div_ceil(256), 1, 1],
            &HeadArgs {
                x: self.logits.addr,
                y: self.logits.addr,
                scale: self.cfg.logit_scale as f32,
                softcap: self.cfg.logit_softcap as f32,
                n: self.cfg.vocab as u32,
                pad: 0,
            },
        );
    }

    /// Debug: layer 0 only, cut after `stage` (0 = embed+unit norm, 1 = +Q/K/V/gate
    /// matvecs, 2 = +vcache+QK-norm/RoPE, 3 = +attention, 4 = +attn_output matvec,
    /// 5 = +post-attn norm+add, 6 = +FFN, 7 = +post-FFN norm+add). No head: the caller
    /// inspects intermediates, then [`Self::record_head_from_res`] if needed.
    pub fn record_layer0_upto(&self, r: &mut Recorder<'_>, tok: u32, stage: u32) {
        let l = &self.layers[0];
        self.dispatch_b(r, &self.embed,
            [N_BLOCKS, 1, 1],
            &EmbedArgs {
                emb: self.emb,
                res: self.res.addr,
                tok,
                pad: 0,
            },
        );
        self.norm(r, self.res.addr, self.ones.addr, self.res.addr, self.cfg.rms_eps);
        if stage == 0 {
            return;
        }
        self.norm(r, self.res.addr, l.attn_norm, self.xn.addr, self.cfg.rms_eps);
        self.mat(r, l.q, l.q_rb, D, NH * HD, self.xn.addr, self.q_raw.addr);
        self.mat(r, l.k, l.k_rb, D, KV_DIM, self.xn.addr, self.k_raw.addr);
        self.mat(r, l.v, l.v_rb, D, KV_DIM, self.xn.addr, self.v_raw.addr);
        self.mat(r, l.gate, l.gate_rb, D, NH * HD, self.xn.addr, self.gate.addr);
        if stage == 1 {
            return;
        }
        self.dispatch_b(r, &self.vcache,
            [1, 1, 1],
            &VcacheArgs {
                src: self.v_raw.addr,
                dst: self.v_cache[0].addr,
                pos: 0,
                pad: 0,
            },
        );
        self.dispatch_b(r, &self.qk,
            [NH, 1, 1],
            &QkArgs {
                x: self.q_raw.addr,
                gamma: l.q_norm,
                y: self.q.addr,
                pos: 0,
                base: self.cfg.rope_freq_base_swa as f32,
                do_rope: 1,
                eps: self.cfg.rms_eps,
                pad: 0,
            },
        );
        self.dispatch_b(r, &self.qk,
            [NKV, 1, 1],
            &QkArgs {
                x: self.k_raw.addr,
                gamma: l.k_norm,
                y: self.k_cache[0].addr,
                pos: 0,
                base: self.cfg.rope_freq_base_swa as f32,
                do_rope: 1,
                eps: self.cfg.rms_eps,
                pad: 0,
            },
        );
        if stage == 2 {
            return;
        }
        self.dispatch_b(r, &self.attn,
            [NH, 1, 1],
            &AttnArgs {
                q: self.q.addr,
                gate: self.gate.addr,
                kc: self.k_cache[0].addr,
                vc: self.v_cache[0].addr,
                o: self.o.addr,
                start: 0,
                abs: 0,
                pad2: 0,
                scale: 1.0 / (HD as f32).sqrt(),
                pad: 0,
            },
        );
        if stage == 3 {
            return;
        }
        self.mat(r, l.attn_output, l.attn_output_rb, NH * HD, D, self.o.addr, self.xn.addr);
        if stage == 4 {
            return;
        }
        self.norm(r, self.xn.addr, l.post_attention_norm, self.xn.addr, self.cfg.post_norm_eps);
        self.add(r, self.res.addr, self.xn.addr, self.res.addr);
        if stage == 5 {
            return;
        }
        self.norm(r, self.res.addr, l.ffn_norm, self.xn.addr, self.cfg.rms_eps);
        self.mat(r, l.ffn_gate, l.ffn_gate_rb, D, FFN, self.xn.addr, self.ffn_g.addr);
        self.mat(r, l.ffn_up, l.ffn_up_rb, D, FFN, self.xn.addr, self.ffn_u.addr);
        self.dispatch_b(r, &self.swiglu,
            [FFN.div_ceil(256), 1, 1],
            &SwigluArgs {
                g: self.ffn_g.addr,
                u: self.ffn_u.addr,
                h: self.ffn_h.addr,
                n: FFN,
                pad: 0,
            },
        );
        self.mat(r, l.ffn_down, l.ffn_down_rb, FFN, D, self.ffn_h.addr, self.ffn_out.addr);
        if stage == 6 {
            return;
        }
        self.norm(r, self.ffn_out.addr, l.post_ffw_norm, self.xn.addr, self.cfg.post_norm_eps);
        self.add(r, self.res.addr, self.xn.addr, self.res.addr);
    }

    pub fn q_raw_buffer(&self) -> &gpu::Buffer {
        &self.q_raw
    }
    pub fn k_raw_buffer(&self) -> &gpu::Buffer {
        &self.k_raw
    }
    pub fn v_raw_buffer(&self) -> &gpu::Buffer {
        &self.v_raw
    }
    pub fn gate_buffer(&self) -> &gpu::Buffer {
        &self.gate
    }
    pub fn q_buffer(&self) -> &gpu::Buffer {
        &self.q
    }
    pub fn o_buffer(&self) -> &gpu::Buffer {
        &self.o
    }
    pub fn xn_buffer(&self) -> &gpu::Buffer {
        &self.xn
    }
    pub fn ffn_out_buffer(&self) -> &gpu::Buffer {
        &self.ffn_out
    }
    pub fn k_cache_buffer(&self, il: usize) -> &gpu::Buffer {
        &self.k_cache[il]
    }
    pub fn v_cache_buffer(&self, il: usize) -> &gpu::Buffer {
        &self.v_cache[il]
    }

    pub fn fin_buffer(&self) -> &gpu::Buffer {
        &self.fin
    }

    /// Debug: embed + unit norm + output norm only (no layers, no matvec, no head).
    pub fn record_head_norm_only(&self, r: &mut Recorder<'_>, tok: u32) {
        self.record_embed_only(r, tok);
        self.norm(
            r,
            self.res.addr,
            self.output_norm,
            self.fin.addr,
            self.cfg.rms_eps,
        );
    }

    /// Debug: embed + unit norm + output norm + output matvec only (no layers, no
    /// `glim_head`); raw logits land in `logits`.
    pub fn record_head_matvec_only(&self, r: &mut Recorder<'_>, tok: u32) {
        self.record_head_norm_only(r, tok);
        self.mat(
            r,
            self.output,
            self.output_rb,
            D,
            self.cfg.vocab as u32,
            self.fin.addr,
            self.logits.addr,
        );
    }

    pub fn logits_buffer(&self) -> &gpu::Buffer {
        &self.logits
    }

    pub fn res_buffer(&self) -> &gpu::Buffer {
        &self.res
    }

    pub fn ones_buffer(&self) -> &gpu::Buffer {
        &self.ones
    }

    /// Debug: record only the embedding gather (no norm).
    pub fn record_embed_raw(&self, r: &mut Recorder<'_>, tok: u32) {
        self.dispatch_b(r, &self.embed,
            [N_BLOCKS, 1, 1],
            &EmbedArgs {
                emb: self.emb,
                res: self.res.addr,
                tok,
                pad: 0,
            },
        );
    }

    /// Debug: record only the embedding gather + unit-weight RMS norm (no layers, no head).
    pub fn record_embed_only(&self, r: &mut Recorder<'_>, tok: u32) {
        self.dispatch_b(r, &self.embed,
            [N_BLOCKS, 1, 1],
            &EmbedArgs {
                emb: self.emb,
                res: self.res.addr,
                tok,
                pad: 0,
            },
        );
        self.norm(r, self.res.addr, self.ones.addr, self.res.addr, self.cfg.rms_eps);
    }

    // --- MG5 prefill helpers ---------------------------------------------------------

    #[allow(clippy::too_many_arguments)] // a kernel recording call
    fn norm_cols(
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
        self.plain.record_norm_cols(r, x, gamma, y, sx, sy, eps, cols);
        r.barrier();
    }

    #[allow(clippy::too_many_arguments)] // a kernel recording call
    fn add_cols(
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
        self.plain.record_add_cols(r, a, b, y, sa, sb, sy, cols);
        r.barrier();
    }

    /// `y[cols][rows] = W[rows, k] · x[cols][k]` for a chunk: the mat-vec path takes four
    /// columns per dispatch, so a wider chunk is walked in sub-batches. Same pipeline as the
    /// single-token `mat`, hence the same arithmetic per (row, column).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)] // a kernel recording call
    fn mat_cols(
        &self,
        r: &mut Recorder<'_>,
        w: u64,
        rb: u64,
        k: u32,
        rows: u32,
        x: u64,
        y: u64,
        x_col: u32,
        y_col: u32,
        cols: u32,
    ) {
        let mut c0 = 0u32;
        while c0 < cols {
            let nb = (cols - c0).min(PF_COLS);
            self.mv.record_batch(
                r,
                GgmlType::Q4_K,
                w,
                u64::from(k),
                rb,
                rows,
                x + u64::from(c0) * u64::from(x_col) * 4,
                y + u64::from(c0) * u64::from(y_col) * 4,
                &crate::matvec::Batch::cols(nb, x_col, y_col),
            );
            r.barrier();
            c0 += nb;
        }
    }

    /// Allocate the chunk buffers of [`Self::record_prefill`] (`chunk` tokens).
    pub fn prefill_bufs(&self, gpu: &Gpu, chunk: u32) -> Result<PfBufs> {
        assert!((1..=PF_CHUNK).contains(&chunk), "prefill chunk {chunk}");
        let f = |n: u64| gpu.buffer(Heap::Device, n).unwrap();
        let c = u64::from(chunk);
        Ok(PfBufs {
            // Mapped and coherent, like `ones`: the caller writes the token ids while the
            // card is idle. (`Heap::Bar` is what the Qwen4 prefill uses through
            // `pending::buffer`; here the plain host heap is the proven one.)
            toks: gpu.buffer(Heap::Host, u64::from(chunk) * 4).unwrap(),
            res: f(c * u64::from(D)),
            xn: f(c * u64::from(D)),
            q: f(c * u64::from(NH * HD)),
            k: f(c * u64::from(KV_DIM)),
            v: f(c * u64::from(KV_DIM)),
            gate: f(c * u64::from(NH * HD)),
            o: f(c * u64::from(NH * HD)),
            ffn_g: f(c * u64::from(FFN)),
            ffn_u: f(c * u64::from(FFN)),
            ffn_h: f(c * u64::from(FFN)),
            ffn_out: f(c * u64::from(D)),
            chunk,
        })
    }

    /// Run `toks` (at most `pf.chunk()` tokens) from absolute position `pos0` through the whole
    /// trunk, writing their K/V into the caches; returns the logits address of the last column
    /// (run the recording, then download [`Self::logits_buffer`]). Exact f32 throughout — the
    /// mat-vec path is the decode pipeline's, four columns per dispatch — so the gate against
    /// [`Self::record_step`] can be tight.
    pub fn record_prefill(
        &self,
        r: &mut Recorder<'_>,
        pf: &mut PfBufs,
        toks: &[u32],
        pos0: u32,
    ) -> Result<u64> {
        self.record_prefill_stop(r, pf, toks, pos0, 0)
    }

    /// [`Self::record_prefill`] with the trunk cut, for the MG5 bisection: `stop` 0 = no cut
    /// (the head runs), 1 = embedding + unit norm only, 2 = layer 0 up to its attention output
    /// (`o`), 3 = layer 0 complete. Returns the logits address only when the head ran.
    pub fn record_prefill_stop(
        &self,
        r: &mut Recorder<'_>,
        pf: &mut PfBufs,
        toks: &[u32],
        pos0: u32,
        stop: u32,
    ) -> Result<u64> {
        let cfg = &self.cfg;
        let n = toks.len() as u32;
        assert!(!toks.is_empty() && n <= pf.chunk, "chunk of {n} tokens over a {}-column buffer", pf.chunk);
        assert!(
            pos0 + n <= self.cap,
            "prefill at {pos0}+{n} would write past the {}-cell cache",
            self.cap
        );
        {
            // SAFETY: the card is idle between recordings (`run` waits for the fence).
            let b = unsafe { pf.toks.bytes_mut() };
            for (i, &t) in toks.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
        }
        self.dispatch_b(
            r,
            &self.embed_chunk,
            [N_BLOCKS, n, 1],
            &EmbedChunkArgs {
                emb: self.emb,
                toks: pf.toks.addr,
                res: pf.res.addr,
                res_stride: D,
                pad: 0,
            },
        );
        self.norm_cols(r, pf.res.addr, self.ones.addr, pf.res.addr, D, D, cfg.rms_eps, n);
        if stop == 1 {
            return Ok(0);
        }
        for (il, l) in self.layers.iter().take(if stop == 0 { usize::MAX } else { 1 }).enumerate() {
            let use_rope = cfg.use_rope(il);
            // the projections read the *normed* residual (`xn`), as the step does — feeding
            // them the raw `res` was the MG5 first-cut bug: the embedding was bit-exact and
            // every projection downstream of it was not
            self.norm_cols(r, pf.res.addr, l.attn_norm, pf.xn.addr, D, D, cfg.rms_eps, n);
            self.mat_cols(r, l.q, l.q_rb, D, NH * HD, pf.xn.addr, pf.q.addr, D, NH * HD, n);
            self.mat_cols(r, l.k, l.k_rb, D, KV_DIM, pf.xn.addr, pf.k.addr, D, KV_DIM, n);
            self.mat_cols(r, l.v, l.v_rb, D, KV_DIM, pf.xn.addr, pf.v.addr, D, KV_DIM, n);
            self.mat_cols(
                r,
                l.gate,
                l.gate_rb,
                D,
                NH * HD,
                pf.xn.addr,
                pf.gate.addr,
                D,
                NH * HD,
                n,
            );
            self.dispatch_b(
                r,
                &self.vcache_cols,
                [1, n, 1],
                &VcacheColsArgs {
                    src: pf.v.addr,
                    dst: self.v_cache[il].addr,
                    src_stride: KV_DIM,
                    pos0,
                    pad: 0,
                },
            );
            for (x, gamma, y, ys, grid) in [
                (
                    pf.q.addr,
                    l.q_norm,
                    pf.q.addr,
                    NH * HD,
                    NH, // Q: normed and roped in place
                ),
                (
                    pf.k.addr,
                    l.k_norm,
                    self.k_cache[il].addr + u64::from(pos0) * u64::from(KV_DIM) * 4,
                    KV_DIM,
                    NKV, // K: straight into the cache at cell `pos0`
                ),
            ] {
                self.dispatch_b(
                    r,
                    &self.qk_cols,
                    [grid, n, 1],
                    &QkColsArgs {
                        x,
                        gamma,
                        y,
                        x_stride: if grid == NH { NH * HD } else { KV_DIM },
                        y_stride: ys,
                        pos0,
                        base: cfg.rope_freq_base_swa as f32,
                        do_rope: use_rope as u32,
                        eps: cfg.rms_eps,
                        pad: 0,
                    },
                );
            }
            let window = if cfg.is_swa(il) {
                cfg.sliding_window as u32
            } else {
                0 // unbounded: the global layers attend the whole context
            };
            self.dispatch_b(
                r,
                &self.attn_chunk,
                [NH, n, 1],
                &AttnChunkArgs {
                    q: pf.q.addr,
                    gate: pf.gate.addr,
                    kc: self.k_cache[il].addr,
                    vc: self.v_cache[il].addr,
                    o: pf.o.addr,
                    q_stride: NH * HD,
                    gate_stride: NH * HD,
                    o_stride: NH * HD,
                    pos0,
                    window,
                    scale: 1.0 / (HD as f32).sqrt(),
                    pad: 0,
                },
            );
            if stop == 2 {
                return Ok(0);
            }
            self.mat_cols(
                r,
                l.attn_output,
                l.attn_output_rb,
                NH * HD,
                D,
                pf.o.addr,
                pf.xn.addr,
                NH * HD,
                D,
                n,
            );
            self.norm_cols(
                r,
                pf.xn.addr,
                l.post_attention_norm,
                pf.xn.addr,
                D,
                D,
                cfg.post_norm_eps,
                n,
            );
            self.add_cols(r, pf.res.addr, pf.xn.addr, pf.res.addr, D, D, D, n);
            self.norm_cols(r, pf.res.addr, l.ffn_norm, pf.xn.addr, D, D, cfg.rms_eps, n);
            self.mat_cols(r, l.ffn_gate, l.ffn_gate_rb, D, FFN, pf.xn.addr, pf.ffn_g.addr, D, FFN, n);
            self.mat_cols(r, l.ffn_up, l.ffn_up_rb, D, FFN, pf.xn.addr, pf.ffn_u.addr, D, FFN, n);
            self.dispatch_b(
                r,
                &self.swiglu,
                [(FFN * n).div_ceil(256), 1, 1],
                &SwigluArgs {
                    g: pf.ffn_g.addr,
                    u: pf.ffn_u.addr,
                    h: pf.ffn_h.addr,
                    n: FFN * n,
                    pad: 0,
                },
            );
            r.barrier();
            self.mat_cols(
                r,
                l.ffn_down,
                l.ffn_down_rb,
                FFN,
                D,
                pf.ffn_h.addr,
                pf.ffn_out.addr,
                FFN,
                D,
                n,
            );
            self.norm_cols(
                r,
                pf.ffn_out.addr,
                l.post_ffw_norm,
                pf.xn.addr,
                D,
                D,
                cfg.post_norm_eps,
                n,
            );
            self.add_cols(r, pf.res.addr, pf.xn.addr, pf.res.addr, D, D, D, n);
        }
        if stop != 0 {
            return Ok(0);
        }
        // the head only matters for the last column: that is the one whose next token we sample
        let last = pf.res.addr + u64::from(n - 1) * u64::from(D) * 4;
        self.norm_cols(r, last, self.output_norm, self.fin.addr, D, D, cfg.rms_eps, 1);
        self.mat(
            r,
            self.output,
            self.output_rb,
            D,
            cfg.vocab as u32,
            self.fin.addr,
            self.logits.addr,
        );
        self.dispatch_b(
            r,
            &self.head,
            [(cfg.vocab as u32).div_ceil(256), 1, 1],
            &HeadArgs {
                x: self.logits.addr,
                y: self.logits.addr,
                scale: cfg.logit_scale as f32,
                softcap: cfg.logit_softcap as f32,
                n: cfg.vocab as u32,
                pad: 0,
            },
        );
        Ok(self.logits.addr)
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [
            self.embed,
            self.qk,
            self.vcache,
            self.attn,
            self.head,
            self.swiglu,
            self.embed_chunk,
            self.qk_cols,
            self.vcache_cols,
            self.attn_chunk,
        ] {
            gpu.destroy_kernel(k);
        }
        let free = |b: gpu::Buffer| gpu.free(b);
        free(self.ones);
        free(self.res);
        free(self.xn);
        free(self.q_raw);
        free(self.k_raw);
        free(self.v_raw);
        free(self.gate);
        free(self.q);
        free(self.o);
        free(self.ffn_g);
        free(self.ffn_u);
        free(self.ffn_h);
        free(self.ffn_out);
        free(self.fin);
        free(self.logits);
        for b in self.k_cache.into_iter().chain(self.v_cache) {
            free(b);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluArgs {
    g: u64,
    u: u64,
    h: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for SwigluArgs {}

// --- MG5: chunked prefill -------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedChunkArgs {
    emb: u64,
    toks: u64,
    res: u64,
    res_stride: u32,
    pad: u32,
}
unsafe impl Args for EmbedChunkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkColsArgs {
    x: u64,
    gamma: u64,
    y: u64,
    x_stride: u32,
    y_stride: u32,
    pos0: u32,
    base: f32,
    do_rope: u32,
    eps: f32,
    pad: u32,
}
unsafe impl Args for QkColsArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct VcacheColsArgs {
    src: u64,
    dst: u64,
    src_stride: u32,
    pos0: u32,
    pad: u32,
}
unsafe impl Args for VcacheColsArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnChunkArgs {
    q: u64,
    gate: u64,
    kc: u64,
    vc: u64,
    o: u64,
    q_stride: u32,
    gate_stride: u32,
    o_stride: u32,
    pos0: u32,
    window: u32,
    scale: f32,
    pad: u32,
}
unsafe impl Args for AttnChunkArgs {}

/// Tokens per prefill chunk. The mat-vec path takes at most four columns per dispatch (the
/// window's `MAX_COLS`), so a chunk is walked in sub-batches of four; the chunk size only sets
/// how many columns the norms, the attention and the cache writes cover at once.
pub const PF_CHUNK: u32 = 64;
/// Columns per mat-vec dispatch.
const PF_COLS: u32 = 4;

/// Chunk buffers of [`GlimmerStep::record_prefill`]. Everything is `[cols][stride]` f32 except
/// `toks` (a mapped u32 buffer the caller fills while the card is idle).
pub struct PfBufs {
    toks: gpu::Buffer,
    res: gpu::Buffer,
    xn: gpu::Buffer,
    q: gpu::Buffer,
    k: gpu::Buffer,
    v: gpu::Buffer,
    gate: gpu::Buffer,
    o: gpu::Buffer,
    ffn_g: gpu::Buffer,
    ffn_u: gpu::Buffer,
    ffn_h: gpu::Buffer,
    ffn_out: gpu::Buffer,
    chunk: u32,
}

impl PfBufs {
    pub fn chunk(&self) -> u32 {
        self.chunk
    }
    pub fn res_buffer(&self) -> &gpu::Buffer {
        &self.res
    }
    pub fn toks_debug(&self) -> &gpu::Buffer {
        &self.toks
    }
    /// Debug getters (MG5 bisection): every buffer is `[chunk][stride]` f32.
    pub fn xn_buffer(&self) -> &gpu::Buffer {
        &self.xn
    }
    pub fn q_buffer(&self) -> &gpu::Buffer {
        &self.q
    }
    pub fn k_buffer(&self) -> &gpu::Buffer {
        &self.k
    }
    pub fn v_buffer(&self) -> &gpu::Buffer {
        &self.v
    }
    pub fn gate_buffer(&self) -> &gpu::Buffer {
        &self.gate
    }
    pub fn o_buffer(&self) -> &gpu::Buffer {
        &self.o
    }
    pub fn ffn_out_buffer(&self) -> &gpu::Buffer {
        &self.ffn_out
    }
    pub fn destroy(self, gpu: &Gpu) {
        let free = |b: gpu::Buffer| gpu.free(b);
        for b in [
            self.toks,
            self.res,
            self.xn,
            self.q,
            self.k,
            self.v,
            self.gate,
            self.o,
            self.ffn_g,
            self.ffn_u,
            self.ffn_h,
            self.ffn_out,
        ] {
            free(b);
        }
    }
}
