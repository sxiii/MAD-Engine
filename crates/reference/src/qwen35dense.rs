//! CPU reference forward pass of AREX-2 (`qwen35` dense 27B), plain fp32 with dequantized
//! weights (TODO AR1).
//!
//! The math follows `research/14-arex2-spec.md`, derived from llama.cpp `src/models/qwen35.cpp`
//! (rdna3 tree, MIT): the same plain residual as the `qwen35moe` reference (no hyper-connections),
//! dense full attention with a **sigmoid** output gate (qwen35.cpp:285), GDN identical to
//! research/01 §5 with the `silu(z)` output gate (qwen35.cpp:373), and a dense SwiGLU FFN per
//! layer instead of the MoE stack. Widths come from the config (5120 embd, 24 ÷ 4 × 256 heads,
//! GDN 16 × 128 keys / 48 × 128 values, FF 17408).
//!
//! The structure mirrors [`super::qwen35`] step for step; the GDN and FFN halves live in
//! `qwen35dense/layers.rs` for the 400-line lint.

use super::ops::{dot, matmul, mrope_cache, rms_norm, rope_apply, round_f16, sigmoid};
mod layers;

use model::{View, qwen35::Qwen35DenseWeights};

#[derive(Debug, Clone, Copy)]
pub struct Q35DOpts {
    /// Activation rounding to emulate llama.cpp's CPU/Q8 activations.
    pub act: super::ops::Act,
}

impl Default for Q35DOpts {
    fn default() -> Self {
        Q35DOpts {
            act: super::ops::Act::F32,
        }
    }
}

#[derive(Clone)]
pub struct Q35DState {
    pub toks: Vec<u32>,
    /// M-RoPE position `(t, y, x)` per cell; equal to the cell index three times in text-only use.
    pub pos: Vec<[u32; 3]>,
    pub next_pos: u32,
    /// Per GDN layer: delta-rule state + conv history (layouts as in the qwen35moe reference).
    pub gdn: Vec<Option<crate::qwen35::Q35GdnState>>,
    /// Per attention layer: normed+roped K/V so far.
    pub kv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
}

impl Q35DState {
    pub fn new(w: &Qwen35DenseWeights) -> Q35DState {
        let c = &w.cfg;
        let conv_dim = 2 * c.ssm_state * c.ssm_groups + c.ssm_inner;
        Q35DState {
            toks: Vec::new(),
            pos: Vec::new(),
            next_pos: 0,
            gdn: (0..c.n_layer)
                .map(|il| {
                    c.is_recurrent(il).then(|| super::qwen35::Q35GdnState {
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

pub struct Q35DReference<'w> {
    w: &'w Qwen35DenseWeights,
    opts: Q35DOpts,
}

impl<'w> Q35DReference<'w> {
    pub fn new(w: &'w Qwen35DenseWeights, opts: Q35DOpts) -> Self {
        assert_eq!(w.cfg.arch, model::Arch::Qwen35Dense);
        Self { w, opts }
    }

    fn mm(&self, v: &View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, self.opts.act)
    }

    fn vecf(&self, v: &View) -> Vec<f32> {
        v.dequant(&self.w.model)
    }

    /// Forward over the whole token list from a fresh state; returns the last-token logits.
    /// Text-only, single sequence, one chunk (tests and parity dumps use short prompts).
    pub fn logits(&self, st: &mut Q35DState, toks: &[u32]) -> Vec<f32> {
        let base = st.next_pos as usize;
        for (i, &tk) in toks.iter().enumerate() {
            st.toks.push(tk);
            let p = (base + i) as u32;
            st.pos.push([p, p, p]);
        }
        st.next_pos += toks.len() as u32;
        self.forward(st, toks, self.w.layers.len())
    }

    /// [`Q35DReference::logits`] with the trunk cut to its first `n` layers (debug bisection of
    /// the GPU decode path, TODO AR2: the state still advances over the whole prompt).
    pub fn logits_upto(&self, st: &mut Q35DState, toks: &[u32], n: usize) -> Vec<f32> {
        let base = st.next_pos as usize;
        for (i, &tk) in toks.iter().enumerate() {
            st.toks.push(tk);
            let p = (base + i) as u32;
            st.pos.push([p, p, p]);
        }
        st.next_pos += toks.len() as u32;
        self.forward(st, toks, n)
    }

    fn forward(&self, st: &mut Q35DState, toks: &[u32], limit: usize) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let d = c.n_embd;
        let t_n = toks.len();
        let pbase = st.toks.len() - t_n;
        let eps = c.rms_eps;
        let mut res = vec![0f32; t_n * d];
        // embedding gather: one row of token_embd per token
        for t in 0..t_n {
            let f = self.w.token_embd.dequant_rows(&w.model, toks[t] as u64, 1);
            res[t * d..(t + 1) * d].copy_from_slice(&f);
        }
        for l in w.layers.iter().take(limit) {
            let il = l.il;
            let an = self.vecf(&l.attn_norm);
            let mut cur = vec![0f32; t_n * d];
            for t in 0..t_n {
                cur[t * d..(t + 1) * d].copy_from_slice(&rms_norm(
                    &res[t * d..(t + 1) * d],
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
                for i in 0..d {
                    res[t * d + i] += mix[t * d + i];
                }
            }
            let pn = self.vecf(&l.post_norm);
            let mut xn = vec![0f32; t_n * d];
            for t in 0..t_n {
                xn[t * d..(t + 1) * d].copy_from_slice(&rms_norm(
                    &res[t * d..(t + 1) * d],
                    Some(&pn),
                    eps,
                ));
            }
            let ffn = self.ffn(&l.ffn, &xn);
            for t in 0..t_n {
                for i in 0..d {
                    res[t * d + i] += ffn[t * d + i];
                }
            }
        }
        let mut fin = vec![0f32; d];
        fin.copy_from_slice(&rms_norm(
            &res[(t_n - 1) * d..t_n * d],
            Some(&self.vecf(&w.output_norm)),
            eps,
        ));
        self.mm(&w.output, &fin)
    }

    /// Dense GQA attention with a sigmoid output gate (qwen35.cpp:254-322), 24 ÷ 4 heads × 256.
    fn attn(
        &self,
        cache: &mut (Vec<f32>, Vec<f32>),
        a: &model::qwen35::Q35Attn,
        x: &[f32],
        pos: &[[u32; 3]],
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let d = c.n_embd;
        let t_n = x.len() / d;
        let (nh, nkv) = (c.n_head, c.n_head_kv);
        let hd = c.head_dim; // 256
        let kv_dim = nkv * hd;
        let eps = c.rms_eps;
        let qg = self.mm(&a.q_gate, x); // T × 2·nh·hd, [head][q|gate] interleaved
        let k0 = self.mm(&a.k, x); // T × kv_dim
        let v0 = self.mm(&a.v, x);
        let qn = self.vecf(&a.q_norm);
        let kn = self.vecf(&a.k_norm);
        let scale = 1.0 / (hd as f32).sqrt();
        // norm + rope per head; the gate rows stay unnormalized
        let mut q = vec![0f32; t_n * nh * hd];
        let mut gate = vec![0f32; t_n * nh * hd];
        let mut k = vec![0f32; t_n * kv_dim];
        for t in 0..t_n {
            for h in 0..nh {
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
                let mut kr = rms_norm(
                    &k0[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd],
                    Some(&kn),
                    eps,
                );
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
        // causal attention, nh/nkv query heads per kv head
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
        let mut og = vec![0f32; o.len()];
        for i in 0..og.len() {
            og[i] = o[i] * sigmoid(gate[i]);
        }
        self.mm(&a.out, &og)
    }
}
