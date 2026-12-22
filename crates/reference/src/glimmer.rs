//! CPU reference forward pass of Muse Glimmer 1.5-30B (`muse-glimmer`), plain fp32 with
//! dequantized weights (MG2, `todo/2026-12-22-muse-glimmer.md`).
//!
//! The math follows `~/ai-models/llama.cpp/src/models/muse-glimmer.cpp` (MIT): a dense
//! all-attention stack, 3 local SWA-2048 + 1 global layers repeating, gated attention,
//! QK-norm before RoPE, `NORM` RoPE (consecutive pairs) on local layers only, post-residual
//! norms applied to the *branch output* (not to the residual) at eps 1e-8, a unit-weight-free
//! RMS norm over the embedding, and a logit-scale + tanh softcap head. Unlike the qwen35
//! references there is no GDN, MoE, PLE, hyper-connections or indexer.
//!
//! State is incremental like [`super::qwen35dense`]: `logits` appends a chunk of tokens,
//! appends its normed+roped K/V to the per-layer cache, and returns the last position's
//! logits. Local layers attend only the last `sliding_window` cache cells (including the
//! query itself); global layers attend the whole context. `Act::F32` is the oracle; with
//! `Act::LlamaCpu` the activations are rounded as ggml-cpu does and K/V are rounded to f16
//! before entering the cache, mirroring llama.cpp's CPU backend defaults.

use super::ops::{dot, matmul, matmul_st, rms_norm, rope_cache, sigmoid, silu};
use model::{View, glimmer::GlimmerWeights};

#[derive(Debug, Clone, Copy)]
pub struct GlimmerOpts {
    /// Activation rounding to emulate llama.cpp's CPU/Q8 activations.
    pub act: super::ops::Act,
}

impl Default for GlimmerOpts {
    fn default() -> Self {
        GlimmerOpts {
            act: super::ops::Act::F32,
        }
    }
}

#[derive(Clone)]
pub struct GlimmerState {
    pub toks: Vec<u32>,
    /// Per layer: `(K, V)` cache, K normed+roped, V raw; `n_past * n_head_kv * head_dim` floats.
    pub kv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

impl GlimmerState {
    pub fn new(w: &GlimmerWeights) -> GlimmerState {
        GlimmerState {
            toks: Vec::new(),
            kv: (0..w.cfg.n_layer)
                .map(|_| Some((Vec::new(), Vec::new())))
                .collect(),
        }
    }
    pub fn n_past(&self) -> usize {
        self.toks.len()
    }
}

pub struct GlimmerReference<'w> {
    w: &'w GlimmerWeights,
    opts: GlimmerOpts,
}

impl<'w> GlimmerReference<'w> {
    pub fn new(w: &'w GlimmerWeights, opts: GlimmerOpts) -> Self {
        assert_eq!(w.cfg.arch, model::Arch::MuseGlimmer);
        Self { w, opts }
    }

    fn mm(&self, v: &View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, self.opts.act)
    }

    fn vecf(&self, v: &View) -> Vec<f32> {
        v.dequant(&self.w.model)
    }

    /// Forward over a chunk appended to `st`; returns the last-token logits.
    pub fn logits(&self, st: &mut GlimmerState, toks: &[u32]) -> Vec<f32> {
        self.forward(st, toks, self.w.layers.len())
    }

    /// [`GlimmerReference::logits`] with the trunk cut to its first `n` layers (debug
    /// bisection of the GPU decode path, MG3); the state still advances over the chunk.
    pub fn logits_upto(&self, st: &mut GlimmerState, toks: &[u32], n: usize) -> Vec<f32> {
        self.forward(st, toks, n.min(self.w.layers.len()))
    }

    fn forward(&self, st: &mut GlimmerState, toks: &[u32], limit: usize) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let d = c.n_embd;
        let t_n = toks.len();
        let pbase = st.toks.len();
        st.toks.extend_from_slice(toks);

        // embedding gather, then the unit-weight RMS norm over the embedding
        // (muse-glimmer.cpp: build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)).
        let mut res = vec![0f32; t_n * d];
        for t in 0..t_n {
            let f = w.token_embd.dequant_rows(&w.model, toks[t] as u64, 1);
            res[t * d..(t + 1) * d].copy_from_slice(&rms_norm(&f, None, c.rms_eps));
        }

        for l in w.layers.iter().take(limit) {
            let il = l.il;
            let cur = self.normed(&l.attn_norm, &res, c.rms_eps);

            // QK-norm before RoPE, per head; the gate reads the pre-attention hidden state.
            let q = self.attn(l, &cur, st.kv[il].as_mut().unwrap(), pbase, t_n);

            // Post-attention norm applies to the branch output, then the residual add.
            let post = self.normed(&l.post_attention_norm, &q, c.post_norm_eps);
            for t in 0..t_n {
                for i in 0..d {
                    res[t * d + i] += post[t * d + i];
                }
            }

            let xn = self.normed(&l.ffn_norm, &res, c.rms_eps);
            let ffn = self.ffn(&l.ffn, &xn);
            let post = self.normed(&l.post_ffw_norm, &ffn, c.post_norm_eps);
            for t in 0..t_n {
                for i in 0..d {
                    res[t * d + i] += post[t * d + i];
                }
            }
        }

        let fin = rms_norm(
            &res[(t_n - 1) * d..t_n * d],
            Some(&self.vecf(&w.output_norm)),
            c.rms_eps,
        );
        let mut logits = self.mm(&w.output, &fin);
        logits.iter_mut().for_each(|v| *v *= c.logit_scale as f32);
        if c.logit_softcap > 0.0 {
            let s = c.logit_softcap as f32;
            logits.iter_mut().for_each(|v| *v = (*v / s).tanh() * s);
        }
        logits
    }

    fn normed(&self, v: &View, x: &[f32], eps: f32) -> Vec<f32> {
        let gamma = self.vecf(v);
        let d = self.w.cfg.n_embd;
        let mut out = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            out.extend(rms_norm(row, Some(&gamma), eps));
        }
        out
    }

    /// GQA attention with a sigmoid output gate (muse-glimmer.cpp:147-191).
    fn attn(
        &self,
        l: &model::glimmer::GlimmerLayer,
        x: &[f32],
        cache: &mut (Vec<f32>, Vec<f32>),
        pbase: usize,
        t_n: usize,
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let kv_dim = nkv * hd;
        let eps = c.rms_eps;
        let q0 = self.mm(&l.q, x); // T × nh*hd
        let k0 = self.mm(&l.k, x); // T × kv_dim
        let v0 = self.mm(&l.v, x);
        let gate0 = self.mm(&l.gate, x); // T × nh*hd
        let qn = self.vecf(&l.q_norm);
        let kn = self.vecf(&l.k_norm);
        let use_rope = c.use_rope(l.il);

        let mut q = vec![0f32; t_n * nh * hd];
        let mut k = vec![0f32; t_n * kv_dim];
        for t in 0..t_n {
            for h in 0..nh {
                let mut qr = rms_norm(
                    &q0[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd],
                    Some(&qn),
                    eps,
                );
                if use_rope {
                    rope_apply_norm(&mut qr, &rope_cache((pbase + t) as f32, hd, c.rope_freq_base_swa as f32));
                }
                q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd].copy_from_slice(&qr);
            }
            for h in 0..nkv {
                let mut kr = rms_norm(
                    &k0[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd],
                    Some(&kn),
                    eps,
                );
                if use_rope {
                    rope_apply_norm(&mut kr, &rope_cache((pbase + t) as f32, hd, c.rope_freq_base_swa as f32));
                }
                k[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd].copy_from_slice(&kr);
            }
        }
        // llama.cpp's attention reads K/V through the cache type (F16 by default)
        let (k, v0): (Vec<f32>, Vec<f32>) = if self.opts.act == super::ops::Act::LlamaCpu {
            (
                k.iter().map(|&v| super::ops::round_f16(v)).collect(),
                v0.iter().map(|&v| super::ops::round_f16(v)).collect(),
            )
        } else {
            (k, v0)
        };
        cache.0.extend_from_slice(&k);
        cache.1.extend_from_slice(&v0);
        let (kc, vc) = (&cache.0, &cache.1);
        let n_before = kc.len() / kv_dim - t_n;
        let window = if c.is_swa(l.il) { c.sliding_window } else { usize::MAX };

        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; t_n * nh * hd];
        for h in 0..nh {
            let kh = (h / (nh / nkv)) * hd;
            for t in 0..t_n {
                let abs = n_before + t; // absolute position of this query
                let start = window_start(abs, window);
                let mut scores = Vec::with_capacity(abs + 1 - start);
                for s in start..=abs {
                    scores.push(
                        dot(
                            &q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd],
                            &kc[s * kv_dim + kh..s * kv_dim + kh + hd],
                        ) * scale,
                    );
                }
                let mx = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let e: Vec<f64> = scores.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (s, &ev) in e.iter().enumerate() {
                    let p = (ev / sum) as f32;
                    let vr = &vc[(start + s) * kv_dim + kh..(start + s) * kv_dim + kh + hd];
                    for i in 0..hd {
                        o[t * nh * hd + h * hd + i] += p * vr[i];
                    }
                }
            }
        }
        // sigmoid gate, then the output projection
        let og: Vec<f32> = o
            .iter()
            .zip(&gate0)
            .map(|(&a, &g)| a * sigmoid(g))
            .collect();
        self.mm(&l.attn_output, &og)
    }

    /// Dense SwiGLU FFN (muse-glimmer.cpp:142-152, `LLM_FFN_SILU`).
    fn ffn(&self, f: &model::glimmer::GlimmerFfn, x: &[f32]) -> Vec<f32> {
        let g = matmul_st(&self.w.model, &f.gate, x, self.opts.act);
        let u = matmul_st(&self.w.model, &f.up, x, self.opts.act);
        let hn: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        matmul_st(&self.w.model, &f.down, &hn, self.opts.act)
    }
}

/// First cache cell a query at absolute position `abs` may attend: the query itself and the
/// `window - 1` cells before it (local SWA layers); `window == usize::MAX` (global layers)
/// reaches back to cell 0.
fn window_start(abs: usize, window: usize) -> usize {
    abs.saturating_sub(window.saturating_sub(1))
}

/// `NORM` RoPE: rotate consecutive pairs `(x[2m], x[2m+1])` by `theta_m` (the `LLAMA_ROPE_TYPE_NORM`
/// used by `muse-glimmer`, unlike the half-offset NEOX layout of [`super::ops::rope_apply`]).
fn rope_apply_norm(x: &mut [f32], cache: &[(f32, f32)]) {
    debug_assert_eq!(x.len(), cache.len() * 2);
    for (m, &(c, s)) in cache.iter().enumerate() {
        let (x0, x1) = (x[2 * m], x[2 * m + 1]);
        x[2 * m] = x0 * c - x1 * s;
        x[2 * m + 1] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::window_start;

    #[test]
    fn window_start_before_boundary() {
        // window 2048: queries at 0..=2047 attend from cell 0
        assert_eq!(window_start(0, 2048), 0);
        assert_eq!(window_start(2046, 2048), 0);
        assert_eq!(window_start(2047, 2048), 0);
    }

    #[test]
    fn window_start_at_and_past_boundary() {
        // the query at 2048 is the first that drops cell 0; window keeps 2048 cells including itself
        assert_eq!(window_start(2048, 2048), 1);
        assert_eq!(window_start(2049, 2048), 2);
        assert_eq!(window_start(4095, 2048), 2048);
        assert_eq!(window_start(100_000, 2048), 100_000 - 2047);
    }

    #[test]
    fn window_start_global_is_unbounded() {
        assert_eq!(window_start(0, usize::MAX), 0);
        assert_eq!(window_start(1_000_000, usize::MAX), 0);
    }
}
