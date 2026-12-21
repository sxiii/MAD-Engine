//! GDN and dense-FFN steps of the AREX-2 (`qwen35`) reference (TODO AR1), split out for the
//! 400-line lint. The GDN is the qwen35moe step with every width read from the config
//! (qwen35.cpp:330-480): 16 × 128 key heads, 48 × 128 value heads, inner 6144, `silu(z)` gate.

use super::Q35DReference;
use crate::ops::{matmul_st, rms_norm, sigmoid, silu, softplus};
use rayon::prelude::*;

impl<'w> Q35DReference<'w> {
    /// Gated delta-net (research/01 §5 with the `silu(z)` output gate of qwen35.cpp:373).
    pub(crate) fn gdn(
        &self,
        st: &mut crate::qwen35::Q35GdnState,
        g: &model::qwen35::Q35Gdn,
        x: &[f32],
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let d = c.n_embd;
        let t_n = x.len() / d;
        let (sd, hk, hv) = (c.ssm_state, c.ssm_groups, c.ssm_dt_rank);
        let key_dim = sd * hk;
        let inner = c.ssm_inner;
        let conv_dim = 2 * key_dim + inner;
        let eps = c.rms_eps;

        let qkv = self.mm(&g.qkv, x); // T × (2·key_dim + inner)
        let z = self.mm(&g.z, x); // T × inner
        let beta = self.mm(&g.beta, x); // T × hv
        let alpha = self.mm(&g.alpha, x);
        let dt_bias = self.vecf(&g.dt_bias);
        let a = self.vecf(&g.a);
        let beta: Vec<f32> = beta.iter().map(|&v| sigmoid(v)).collect();
        let sp: Vec<f32> = alpha
            .iter()
            .enumerate()
            .map(|(k, &v)| softplus(v + dt_bias[k % hv]))
            .collect();
        let gate: Vec<f32> = sp.iter().enumerate().map(|(k, &v)| v * a[k % hv]).collect();

        // causal conv, kernel 4, over [history | T new]
        let cw = self.vecf(&g.conv1d); // w[k + kc·ch]
        let kc = c.ssm_conv_kernel;
        let mut seq = st.conv.clone();
        seq.extend_from_slice(&qkv);
        let mut raw = vec![0f32; t_n * conv_dim];
        for t in 0..t_n {
            for ch in 0..conv_dim {
                let mut y = 0f32;
                for k in 0..kc {
                    y += cw[k + kc * ch] * seq[(t + k) * conv_dim + ch];
                }
                raw[t * conv_dim + ch] = y;
            }
        }
        st.conv = seq[seq.len() - (kc - 1) * conv_dim..].to_vec();
        let cv: Vec<f32> = raw.iter().map(|&v| silu(v)).collect();

        // l2-normalised q, k (llama.cpp: rms_norm(x, eps/128)/sqrt(128)); v as is
        let mut q = vec![0f32; t_n * key_dim];
        let mut k = vec![0f32; t_n * key_dim];
        let mut v = vec![0f32; t_n * inner];
        for t in 0..t_n {
            let row = &cv[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..hk {
                for (dst, off) in [(&mut q, 0), (&mut k, key_dim)] {
                    let src = &row[off + h * sd..off + (h + 1) * sd];
                    let ss: f64 = src.iter().map(|&u| u as f64 * u as f64).sum();
                    let mean = (ss / sd as f64) as f32;
                    let sc = 1.0 / (mean + eps / sd as f32).sqrt() / (sd as f32).sqrt();
                    for i in 0..sd {
                        dst[t * key_dim + h * sd + i] = src[i] * sc;
                    }
                }
            }
            v[t * inner..(t + 1) * inner].copy_from_slice(&row[2 * key_dim..]);
        }

        // delta rule, one value head per task
        let hs = sd * sd;
        let scale = 1.0 / (sd as f32).sqrt();
        let mut o = vec![0f32; t_n * inner];
        let outs: Vec<Vec<f32>> = st
            .s
            .par_chunks_mut(hs)
            .enumerate()
            .map(|(j, s)| {
                let h = j % hk;
                let mut oj = vec![0f32; t_n * sd];
                let mut d = vec![0f32; sd];
                for t in 0..t_n {
                    let decay = gate[t * hv + j].exp();
                    let b = beta[t * hv + j];
                    let kk = &k[t * key_dim + h * sd..t * key_dim + (h + 1) * sd];
                    let qq = &q[t * key_dim + h * sd..t * key_dim + (h + 1) * sd];
                    let vv = &v[t * inner + j * sd..t * inner + (j + 1) * sd];
                    s.iter_mut().for_each(|x| *x *= decay);
                    for r in 0..sd {
                        let sr = &s[r * sd..(r + 1) * sd];
                        let kv: f32 = sr.iter().zip(kk).map(|(a, b)| a * b).sum();
                        d[r] = (vv[r] - kv) * b;
                    }
                    for r in 0..sd {
                        let sr = &mut s[r * sd..(r + 1) * sd];
                        for i in 0..sd {
                            sr[i] += kk[i] * d[r];
                        }
                    }
                    for r in 0..sd {
                        let sr = &s[r * sd..(r + 1) * sd];
                        oj[t * sd + r] = sr.iter().zip(qq).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                }
                oj
            })
            .collect();
        for (j, oj) in outs.iter().enumerate() {
            for t in 0..t_n {
                o[t * inner + j * sd..t * inner + (j + 1) * sd]
                    .copy_from_slice(&oj[t * sd..(t + 1) * sd]);
            }
        }

        // gated RMS norm per head — silu(z) — then the output projection
        let nw = self.vecf(&g.norm);
        let mut y = vec![0f32; o.len()];
        for (hix, oh) in o.chunks_exact(sd).enumerate() {
            let n = rms_norm(oh, None, eps);
            for i in 0..sd {
                y[hix * sd + i] = n[i] * nw[i] * silu(z[hix * sd + i]);
            }
        }
        self.mm(&g.out, &y)
    }

    /// Dense SwiGLU FFN (qwen35.cpp:485-499, `LLM_FFN_SILU`): no router, no shared expert.
    pub(crate) fn ffn(&self, f: &model::qwen35::Q35DFFN, x: &[f32]) -> Vec<f32> {
        let g = matmul_st(&self.w.model, &f.gate, x, self.opts.act);
        let u = matmul_st(&self.w.model, &f.up, x, self.opts.act);
        let hn: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        matmul_st(&self.w.model, &f.down, &hn, self.opts.act)
    }
}
