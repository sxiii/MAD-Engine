//! GDN and MoE steps of the `qwen35moe` reference (TODO QM2), split out for the 400-line lint.

use super::{D, Q35GdnState, Q35Reference};
use crate::ops::{matmul_st, rms_norm, sigmoid, silu, softplus};
use model::Moe;
use rayon::prelude::*;

impl<'w> Q35Reference<'w> {
    /// Gated delta-net (research/01 §5 with the `silu(z)` output gate of qwen35moe.cpp:272-275).
    pub(crate) fn gdn(
        &self,
        st: &mut Q35GdnState,
        g: &model::qwen35::Q35Gdn,
        x: &[f32],
    ) -> Vec<f32> {
        let c = &self.w.cfg;
        let t_n = x.len() / D;
        let (sd, hk, hv) = (c.ssm_state, c.ssm_groups, c.ssm_dt_rank);
        let key_dim = sd * hk;
        let conv_dim = 2 * key_dim + c.ssm_inner;
        let eps = c.rms_eps;

        let qkv = self.mm(&g.qkv, x); // T × 8192
        let z = self.mm(&g.z, x); // T × 4096
        let beta = self.mm(&g.beta, x); // T × 32
        let alpha = self.mm(&g.alpha, x); // T × 32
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
        let cw = self.vecf(&g.conv1d); // w[k + 4 ch]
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
        let mut v = vec![0f32; t_n * c.ssm_inner];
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
            v[t * c.ssm_inner..(t + 1) * c.ssm_inner].copy_from_slice(&row[2 * key_dim..]);
        }

        // delta rule, one value head per task
        let hs = sd * sd;
        let scale = 1.0 / (sd as f32).sqrt();
        let mut o = vec![0f32; t_n * c.ssm_inner];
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
                    let vv = &v[t * c.ssm_inner + j * sd..t * c.ssm_inner + (j + 1) * sd];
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
                o[t * c.ssm_inner + j * sd..t * c.ssm_inner + (j + 1) * sd]
                    .copy_from_slice(&oj[t * sd..(t + 1) * sd]);
            }
        }

        // gated RMS norm per head — silu(z) here, sigmoid(z) in qwen4exp — then the output projection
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

    /// Routed experts + gated shared expert (qwen35moe.cpp:492-545, same math as research/01 §7).
    pub(crate) fn moe(&self, m: &Moe, x: &[f32]) -> Vec<f32> {
        use std::collections::BTreeMap;
        let c = &self.w.cfg;
        let t_n = x.len() / D;
        let (ne, nu) = (c.n_expert, c.n_expert_used);
        let logits = self.mm(&m.router, x);
        let mut probs = vec![0f32; logits.len()];
        for (lr, pr) in logits.chunks_exact(ne).zip(probs.chunks_exact_mut(ne)) {
            let mx = lr.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f64> = lr.iter().map(|&v| ((v - mx) as f64).exp()).collect();
            let s: f64 = e.iter().sum();
            for (p, v) in pr.iter_mut().zip(e) {
                *p = (v / s) as f32;
            }
        }
        let mut sel = vec![0usize; t_n * nu];
        let mut wts = vec![0f32; t_n * nu];
        for t in 0..t_n {
            let pr = &probs[t * ne..(t + 1) * ne];
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]).then(a.cmp(&b)));
            let sum: f32 = idx[..nu].iter().map(|&e| pr[e]).sum();
            let den = sum.max(6.103_515_6e-5);
            for n in 0..nu {
                sel[t * nu + n] = idx[n];
                wts[t * nu + n] = pr[idx[n]] / den;
            }
        }
        let mut by_e: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, &e) in sel.iter().enumerate() {
            by_e.entry(e).or_default().push(k);
        }
        let act = self.opts.act;
        let md = &self.w.model;
        let results: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .map(|(e, ks)| {
                let xs: Vec<f32> = ks
                    .iter()
                    .flat_map(|&k| x[(k / nu) * D..(k / nu + 1) * D].iter().copied())
                    .collect();
                let gt = matmul_st(md, &m.gate.expert(e as u64), &xs, act);
                let up = matmul_st(md, &m.up.expert(e as u64), &xs, act);
                let hn: Vec<f32> = gt.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                (ks, matmul_st(md, &m.down.expert(e as u64), &hn, act))
            })
            .collect();
        let mut ys = vec![0f32; t_n * nu * D];
        for (ks, y) in results {
            for (n, &k) in ks.iter().enumerate() {
                ys[k * D..(k + 1) * D].copy_from_slice(&y[n * D..(n + 1) * D]);
            }
        }
        let mut moe = vec![0f32; t_n * D];
        for t in 0..t_n {
            for n in 0..nu {
                let wv = wts[t * nu + n];
                let y = &ys[(t * nu + n) * D..(t * nu + n + 1) * D];
                for i in 0..D {
                    moe[t * D + i] += wv * y[i];
                }
            }
        }
        let g = self.mm(&m.sh_gate, x);
        let u = self.mm(&m.sh_up, x);
        let hn: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let sh = self.mm(&m.sh_down, &hn);
        let sgl = self.mm(&m.sh_gate_inp, x);
        let sg: Vec<f32> = sgl.iter().map(|&v| sigmoid(v)).collect();
        let mut shg = sh;
        for t in 0..t_n {
            for i in 0..D {
                shg[t * D + i] *= sg[t];
            }
        }
        moe.iter().zip(&shg).map(|(a, b)| a + b).collect()
    }
}
