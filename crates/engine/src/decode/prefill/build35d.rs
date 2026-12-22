//! Allocation of the `qwen35` dense prefill scratch (AREX-2, TODO AR2): the plan of `layout35d`,
//! the two chunked GDN kernels and the shared product machinery. The hyper-connection, PLE, MTP,
//! MoE and indexer pieces of [`Prefill`] are built but never dispatched on this path (the struct
//! keeps one shape for every arch); `pair`, the expert kernels and the tuning overrides stay off.

use super::*;

impl Prefill {
    /// The prefill scratch of the `qwen35` dense path at context `ctx` (no tiered cache: the
    /// dense path serves untiered only, like `qwen35moe`).
    pub(in crate::decode) fn new35d(gpu: &Gpu, ctx: u32) -> Result<Prefill> {
        let (mut a, plan) = Self::plan35d(ctx, pf_max());
        let bytes = plan.bytes();
        let pstep_bytes = PS_ROUND + 16 * u64::from(pf_max() / att_round());
        // the PLE rows stay unallocated in spirit (the arch has no PLE); one small BAR block keeps
        // the struct's buffer whole
        let ple_bytes = pf_max() as u64 * 2048 * 4;
        let buf = crate::pending::buffer(gpu, Heap::Device, bytes)?;
        let pstep = crate::pending::buffer(gpu, Heap::Bar, pstep_bytes)?;
        let ple_emb = crate::pending::buffer(gpu, Heap::Bar, ple_bytes)?;
        let o = buf.addr;
        for x in [
            &mut a.res,
            &mut a.mixed,
            &mut a.mixed16,
            &mut a.mixed16_lo,
            &mut a.out,
            &mut a.wbig,
            &mut a.fam,
        ] {
            *x += o;
        }
        let k = |n: &'static str, s: &[u8]| gpu.kernel(n, s, 32, &[]);
        let gemm = Gemm::new(gpu, prefill_format() == PrefillFormat::Split)?;
        Ok(Prefill {
            #[cfg(feature = "kernel-tuning")]
            delta_prep: None,
            gemm,
            upmix: None,
            exp_gu: None,
            pre: k("pf_hc_pre", kernels::PF_HC_PRE)?,
            mid: k("pf_hc_mid", kernels::PF_HC_MID)?,
            post: k("pf_hc_post", kernels::PF_HC_POST)?,
            comb: k("pf_combine", kernels::PF_COMBINE)?,
            conv: k("pf_gdn_conv35", kernels::PF_GDN_CONV35)?,
            delta: (k("pf_gdn_delta35", kernels::PF_GDN_DELTA35)?, 4),
            ple_mix: k("pf_ple_mix", kernels::PF_PLE_MIX)?,
            ple_conv: k("pf_ple_conv", kernels::PF_PLE_CONV)?,
            mtp_in_batch: None,
            sort: k("pf_moe_sort", kernels::PF_MOE_SORT)?,
            gather: k("pf_moe_gather", kernels::PF_MOE_GATHER)?,
            attn_q8: gpu.kernel("pf_attn_q8", kernels::PF_ATTN_Q8, 32, &[0, 0])?,
            attn_q8_ring: None,
            pair: None,
            attn_f32: true,
            score_mm: None,
            exp: Vec::new(),
            exp1: Vec::new(),
            exp_int: None,
            dense2: false,
            moe_mv: false,
            exp_split: prefill_format() != PrefillFormat::F16,
            buf: buf.commit(),
            exact: std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            pstep: pstep.commit(),
            ple_emb: ple_emb.commit(),
            a,
            img: None,
            img_on: false,
            stage_on: false,
            stage_samples: None,
            xtx: None,
            batch: None,
            narrow: None,
            ring_end: None,
        })
    }
}
