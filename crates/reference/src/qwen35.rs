//! CPU reference forward pass of Qwen3.6-35B-A3B (`qwen35moe`), plain fp32 with dequantized
//! weights (TODO QM2).
//!
//! The math follows `research/13-qwen35moe-spec.md`, derived from llama.cpp
//! `src/models/qwen35moe.cpp` (rdna3 tree, MIT): plain 2048-wide residual (no hyper-connections),
//! dense full attention with a sigmoid output gate, GDN identical to research/01 §5 **except** the
//! output gate is `silu(z)` (`build_norm_gated`, qwen35moe.cpp:272-275) where qwen4exp used
//! `sigmoid(z)`, and the MoE stack is the same softmax top-8 + gated shared expert.
//!
//! Not yet checked against llama.cpp graph tensors (parity is QM5); the structure mirrors
//! `Reference::gdn` / `Reference::moe` step for step.

use super::ops::{dot, matmul, mrope_cache, rms_norm, rope_apply, round_f16, sigmoid};
mod layers;

use model::{Arch, View, qwen35::Qwen35Weights};

const D: usize = 2048;

#[derive(Debug, Clone, Copy)]
pub struct Q35Opts {
    /// Activation rounding to emulate llama.cpp's Q8 activations (`Act::Q8` etc.).
    pub act: super::ops::Act,
}

impl Default for Q35Opts {
    fn default() -> Self {
        Q35Opts {
            act: super::ops::Act::F32,
        }
    }
}

#[derive(Clone)]
pub struct Q35State {
    pub toks: Vec<u32>,
    /// M-RoPE position `(t, y, x)` per cell; equal to the cell index three times in text-only use.
    pub pos: Vec<[u32; 3]>,
    pub next_pos: u32,
    /// Per GDN layer: delta-rule state + conv history (same layouts as the qwen4 reference).
    pub gdn: Vec<Option<Q35GdnState>>,
    /// Per attention layer: normed+roped K/V so far.
    pub kv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

#[derive(Clone)]
pub struct Q35GdnState {
    /// `s[i + 128 r + 16384 j] = S_j[i][r]`, llama.cpp memory order.
    pub s: Vec<f32>,
    /// Last 3 conv inputs (pre-conv q|k|v), time-major, oldest first.
    pub conv: Vec<f32>,
}

impl Q35State {
    pub fn new(w: &Qwen35Weights) -> Q35State {
        let c = &w.cfg;
        let conv_dim = 2 * c.ssm_state * c.ssm_groups + c.ssm_inner;
        Q35State {
            toks: Vec::new(),
            pos: Vec::new(),
            next_pos: 0,
            gdn: (0..c.n_layer)
                .map(|il| {
                    c.is_recurrent(il).then(|| Q35GdnState {
                        s: vec![0.0; c.ssm_state * c.ssm_inner],
                        conv: vec![0.0; (c.ssm_conv_kernel - 1) * conv_dim],
                    })
                })
                .collect(),
            kv: (0..c.n_layer)
                .map(|il| (!c.is_recurrent(il)).then(|| (Vec::new(), Vec::new())))
                .collect(),
        }
    }
    pub fn n_past(&self) -> usize {
        self.toks.len()
    }
}

pub struct Q35Reference<'w> {
    w: &'w Qwen35Weights,
    opts: Q35Opts,
    /// Collect per-layer (mixer out, ffn out) for the parity diagnostics (QM2).
    trace: bool,
}

impl<'w> Q35Reference<'w> {
    pub fn new(w: &'w Qwen35Weights, opts: Q35Opts) -> Self {
        assert_eq!(w.cfg.arch, Arch::Qwen35Moe);
        Self {
            w,
            opts,
            trace: false,
        }
    }

    pub fn with_trace(mut self) -> Self {
        self.trace = true;
        self
    }

    fn mm(&self, v: &View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, self.opts.act)
    }

    fn vecf(&self, v: &View) -> Vec<f32> {
        v.dequant(&self.w.model)
    }

    /// Forward over the whole token list from a fresh state; returns the last-token logits.
    /// Text-only, single sequence, one chunk (tests and parity dumps use short prompts).
    pub fn logits(&self, st: &mut Q35State, toks: &[u32]) -> Vec<f32> {
        self.logits_traced(st, toks, None)
    }

    /// Like [`logits`], and with `Some(out)` appends one `T × 2048` row per layer: the mixer
    /// output (llama.cpp `linear_attn_out` / `attn_output`) then the FFN output (`ffn_out`).
    pub fn logits_traced(
        &self,
        st: &mut Q35State,
        toks: &[u32],
        out: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let base = st.next_pos as usize;
        for (i, &tk) in toks.iter().enumerate() {
            st.toks.push(tk);
            let p = (base + i) as u32;
            st.pos.push([p, p, p]);
        }
        st.next_pos += toks.len() as u32;
        self.forward(st, toks, out)
    }

    fn forward(
        &self,
        st: &mut Q35State,
        toks: &[u32],
        mut out: Option<&mut Vec<Vec<f32>>>,
    ) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let t_n = toks.len();
        let pbase = st.toks.len() - t_n;
        let eps = c.rms_eps;
        let mut res = vec![0f32; t_n * D];
        // embedding gather: one row of token_embd per token
        for t in 0..t_n {
            let f = self.w.token_embd.dequant_rows(&w.model, toks[t] as u64, 1);
            res[t * D..(t + 1) * D].copy_from_slice(&f);
        }
        for l in &w.layers {
            let il = l.il;
            let an = self.vecf(&l.attn_norm);
            let mut cur = vec![0f32; t_n * D];
            for t in 0..t_n {
                cur[t * D..(t + 1) * D].copy_from_slice(&rms_norm(
                    &res[t * D..(t + 1) * D],
                    Some(&an),
                    eps,
                ));
            }
            let mix = match &l.mixer {
                model::qwen35::Q35Mixer::Gdn(g) => self.gdn(st.gdn[il].as_mut().unwrap(), g, &cur),
                model::qwen35::Q35Mixer::Attn(a) => self.attn(
                    st.kv[il].as_mut().unwrap(),
                    a,
                    &cur,
                    &st.pos[pbase..pbase + t_n],
                ),
            };
            for t in 0..t_n {
                for i in 0..D {
                    res[t * D + i] += mix[t * D + i];
                }
            }
            let pn = self.vecf(&l.post_norm);
            let mut xn = vec![0f32; t_n * D];
            for t in 0..t_n {
                xn[t * D..(t + 1) * D].copy_from_slice(&rms_norm(
                    &res[t * D..(t + 1) * D],
                    Some(&pn),
                    eps,
                ));
            }
            let ffn = self.moe(&l.moe, &xn);
            if let Some(o) = out.as_deref_mut() {
                o.push(mix.clone());
                o.push(ffn.clone());
            }
            for t in 0..t_n {
                for i in 0..D {
                    res[t * D + i] += ffn[t * D + i];
                }
            }
        }
        let mut fin = vec![0f32; D];
        fin.copy_from_slice(&rms_norm(
            &res[(t_n - 1) * D..t_n * D],
            Some(&self.vecf(&w.output_norm)),
            eps,
        ));
        self.mm(&w.output, &fin)
    }

    /// Dense GQA attention with a sigmoid output gate (qwen35moe.cpp:278-357).
    fn attn(
        &self,
        cache: &mut (Vec<f32>, Vec<f32>),
        a: &model::qwen35::Q35Attn,
        x: &[f32],
        pos: &[[u32; 3]],
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let t_n = x.len() / D;
        let (nh, nkv) = (c.n_head, c.n_head_kv);
        let hd = c.head_dim; // 256
        let kv_dim = nkv * hd; // 512
        let eps = c.rms_eps;
        let qg = self.mm(&a.q_gate, x); // T × 8192, [head][q|gate] interleaved
        let k0 = self.mm(&a.k, x); // T × 512
        let v0 = self.mm(&a.v, x); // T × 512
        let qn = self.vecf(&a.q_norm);
        let kn = self.vecf(&a.k_norm);
        let scale = 1.0 / (hd as f32).sqrt();
        // norm + rope per head
        let mut q = vec![0f32; t_n * nh * hd];
        let mut gate = vec![0f32; t_n * nh * hd];
        let mut k = vec![0f32; t_n * kv_dim];
        for t in 0..t_n {
            for h in 0..nh {
                // llama.cpp normalizes the Q view of hd dims per head (ggml_rms_norm reduces axis 0
                // over the [n_embd_head, n_head, n_tokens] view); the gate rows stay unnormalized
                let qr = rms_norm(
                    &qg[t * nh * 2 * hd + h * 2 * hd..t * nh * 2 * hd + h * 2 * hd + hd],
                    Some(&qn),
                    eps,
                );
                for i in 0..hd {
                    q[t * nh * hd + h * hd + i] = qr[i];
                    gate[t * nh * hd + h * hd + i] = qg[t * nh * 2 * hd + h * 2 * hd + hd + i];
                }
                let cache_q = mrope_cache(pos[t], c.rope_dims, c.rope_freq_base as f32);
                rope_apply(
                    &mut q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd],
                    &cache_q,
                );
            }
            for h in 0..nkv {
                let kr = rms_norm(
                    &k0[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd],
                    Some(&kn),
                    eps,
                );
                let mut kr = kr;
                let cache_k = mrope_cache(pos[t], c.rope_dims, c.rope_freq_base as f32);
                rope_apply(&mut kr, &cache_k);
                k[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd].copy_from_slice(&kr);
            }
        }
        // llama.cpp's attention reads K/V through the cache type (F16 by default)
        let k: Vec<f32> = k.iter().map(|&x| round_f16(x)).collect();
        let v0: Vec<f32> = v0.iter().map(|&x| round_f16(x)).collect();
        cache.0.extend_from_slice(&k);
        cache.1.extend_from_slice(&v0);
        let (kc, vc) = (&cache.0, &cache.1);
        let n_past = kc.len() / kv_dim - t_n;
        // causal attention, 8 query heads per kv head
        let mut o = vec![0f32; t_n * nh * hd];
        for h in 0..nh {
            let kh = (h / (nh / nkv)) * hd;
            for t in 0..t_n {
                let mut scores = Vec::with_capacity(n_past + t + 1);
                for s in 0..n_past + t + 1 {
                    let sc = dot(
                        &q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd],
                        &kc[s * kv_dim + kh..s * kv_dim + kh + hd],
                    ) * scale;
                    scores.push(sc);
                }
                let mx = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let e: Vec<f64> = scores.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (s, &ev) in e.iter().enumerate() {
                    let p = (ev / sum) as f32;
                    let vr = &vc[s * kv_dim + kh..s * kv_dim + kh + hd];
                    for i in 0..hd {
                        o[t * nh * hd + h * hd + i] += p * vr[i];
                    }
                }
            }
        }
        // sigmoid gate, then the output projection
        let mut g = vec![0f32; t_n * nh * hd];
        for i in 0..g.len() {
            g[i] = sigmoid(gate[i]);
        }
        let mut og = vec![0f32; o.len()];
        for i in 0..o.len() {
            og[i] = o[i] * g[i];
        }
        self.mm(&a.out, &og)
    }
}
