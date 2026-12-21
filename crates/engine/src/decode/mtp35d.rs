//! The sidecar's prefill cache fill and the test-facing single step, split out of
//! [`super::mtp35`] to stay under the file-length limit.

use super::mtp35::{In35Args, Kv35Args, h_norm_mode};
use super::*;

/// One sidecar draft step's reach (the qwen4exp [`MtpRun`], reused).
type Step35 = MtpRun;

impl<'g> Decoder<'g> {
    /// The sidecar cache cells of a prefill chunk ([`super::mtp`]'s `pf_mtp` at the sidecar): for
    /// every real token t, `mtp_in35` (token from the chunk's step buffer, hidden row of t − 1 —
    /// zeros for t = 0) → `eh_proj` → attn norm → k / v projections → `mtp_kv35` appends the cell
    /// at the position the host wrote to `pos35`. No attention runs: the cells only have to be
    /// there for the drafts.
    pub(super) fn pf_mtp35d(
        &self,
        r: &mut Recorder<'_>,
        pf: &super::prefill::Prefill,
        nr: u32,
        res: u64,
    ) {
        let (k, s) = (&self.k, &self.s);
        let sc = self.mtp35.as_ref().expect("no sidecar");
        let w = &sc.w;
        let rope_scale = self.rope_base.powf(-2.0 / 32.0);
        let hnorm = h_norm_mode();
        for t in 0..nr as u64 {
            let h = if t == 0 {
                sc.h_zero
            } else {
                let raw = res + (t - 1) * 8192 * 4;
                if hnorm >= 1 {
                    // mode ≥ 1: the fill's h rows are the post-output_norm hidden state, as
                    // llama.cpp's draft-mtp catch-up rows are (the raw residual measures worse)
                    k.plain
                        .record_norm(r, raw, self.out_norm, sc.h_norm, self.eps);
                    r.barrier();
                    sc.h_norm
                } else {
                    raw
                }
            };
            r.dispatch(
                &k.mtp_in35,
                [1, 1, 1],
                &In35Args {
                    tok: pf.pstep.addr + 4 + 4 * t,
                    emb: w.emb,
                    enorm: w.enorm,
                    hnorm: w.hnorm,
                    h,
                    cat: sc.cat,
                    eps: self.eps,
                    pad: 0,
                    row_bytes: w.emb_rb as u32,
                    rows: N_VOCAB,
                },
            );
            r.barrier();
            k.mv.record(r, w.eh_ty, w.eh, 10_240, w.eh_rb, 5120, sc.cat, s.m_res[0]);
            r.barrier();
            k.plain
                .record_norm(r, s.m_res[0], w.attn_norm, s.mixed, self.eps);
            r.barrier();
            let (a, kn) = (&w.attn, w.attn.k_norm);
            k.mv.record(r, a.k.ty, a.k.addr, 5120, a.k.rb, 1024, s.mixed, sc.kf);
            k.mv.record(r, a.v.ty, a.v.addr, 5120, a.v.rb, 1024, s.mixed, sc.vf);
            r.barrier();
            r.dispatch(
                &k.mtp_kv35,
                [4, 1, 1],
                &Kv35Args {
                    step: sc.pos35.addr + 4 * t,
                    kf: sc.kf,
                    vf: sc.vf,
                    kn,
                    kc: sc.cache.k(),
                    vc: sc.cache.v(),
                    eps: self.eps,
                    rope_scale,
                    pad: 0,
                },
            );
            r.barrier();
        }
    }

    /// Debug / test: one sidecar step for token `tok` at `pos` with the host-given hidden row `h`
    /// (5120). Returns the greedy draft, the logits and h_out.
    pub fn mtp_debug35(
        &mut self,
        tok: u32,
        pos: u32,
        h: &[f32],
    ) -> Result<(SampleOut, Vec<f32>, Vec<f32>)> {
        assert_eq!(h.len(), 5120);
        assert!(self.mtp35.is_some(), "no MTP sidecar");
        self.tier_before(tier::MTP, pos, 1)?;
        if self.cmd_mtp.is_none() {
            let st = self.step.addr;
            let mut r = self.gpu.record(false)?;
            let h_out = self.record_mtp35_step(
                &mut r,
                st + STEP_MTP_TOK,
                st + STEP_MTP_POS,
                st + STEP_MTP_H,
                Step35::Draft(st + STEP_MTP_OUT),
            );
            assert_eq!(h_out, self.s.m_res[0]);
            r.barrier_host();
            self.cmd_mtp = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        b[STEP_MTP_TOK as usize..][..4].copy_from_slice(&tok.to_le_bytes());
        b[STEP_MTP_POS as usize..][..4].copy_from_slice(&pos.to_le_bytes());
        let o = STEP_MTP_H as usize;
        for (i, v) in h.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.run(self.cmd_mtp.as_ref().unwrap())?;
        let so_off = STEP_MTP_OUT as usize;
        let so = SampleOut::from_bytes(&b[so_off..so_off + SampleOut::BYTES as usize]);
        let mut hb = vec![0u8; 5120 * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.m_res[0] - self.scratch.buffer.addr,
            &mut hb,
        )?;
        let f = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        Ok((so, self.logits()?, f(&hb)))
    }

    /// Debug / test: the residual row the last trunk step produced (8192 f32; the first 5120 are
    /// the hidden state the sidecar consumes as h — the `h0` that [`super::mtp35`]'s `draft35`
    /// chains from).
    pub fn mtp_res_final(&mut self) -> Result<Vec<f32>> {
        let len = 8192 * 4;
        let mut v = vec![0u8; len];
        let mut done = false;
        for ar in [&self.scratch, &self.states, &self.wscratch] {
            let (lo, hi) = (ar.buffer.addr, ar.buffer.addr + ar.buffer.size);
            if self.res_final >= lo && self.res_final + len as u64 <= hi {
                self.gpu.download(&ar.buffer, self.res_final - lo, &mut v)?;
                done = true;
                break;
            }
        }
        assert!(done, "res_final {:#x} not inside any arena", self.res_final);
        Ok(v.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Debug / test: the first `cells` K / V cells of the sidecar cache as f16 bit patterns —
    /// 4 kv heads × 256 values per plane per cell, cell-major (the layout `mtp_kv35` writes).
    pub fn mtp_cache_cells(&self, cells: u32) -> Result<(Vec<u16>, Vec<u16>)> {
        let sc = self.mtp35.as_ref().expect("no sidecar");
        let len = cells as u64 * sc.cache.cell();
        let dl = |addr: u64| -> Result<Vec<u16>> {
            let mut b = vec![0u8; len as usize];
            self.gpu
                .download(sc.cache_buf(), addr - sc.cache.base, &mut b)?;
            Ok(b.chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        Ok((dl(sc.cache.k())?, dl(sc.cache.v())?))
    }
}
