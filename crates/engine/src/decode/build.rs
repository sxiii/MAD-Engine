//! Allocation of the per-sequence memory and the kernels.

use super::*;
mod pending;
mod size;
use super::scratch::Sizes;
use crate::pending::Pending;
use size::step_scratch;
pub use size::text_buffers;

fn check_layout(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<()> {
    if !crate::attn::valid_layout(ctx, hot, q8, seqs) {
        return Err(gpu::Error::Missing(format!(
            "unsupported decoder layout (ctx={ctx}, hot={hot}, q8={q8}, seqs={seqs})"
        )));
    }
    Ok(())
}

impl<'g> Decoder<'g> {
    /// [`Decoder::with_vision`] with `seqs` resident sequences (TODO MA2, `decode/seat.rs`): each has
    /// `ctx` cells with `hot` of them on the card ([`crate::attn::seq_room`] shares out what one
    /// sequence has), and the decoder works on one at a time ([`Decoder::seq_switch`]). 1 = the
    /// decoder as it always was.
    #[allow(clippy::too_many_arguments)]
    pub fn with_seqs(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
        vision: bool,
        seqs: usize,
    ) -> Result<Decoder<'g>> {
        Self::with_seqs_budget(
            gpu, w, ctx, eps, rope_base, timed, kv_q8, hot, vision, seqs, None,
        )
    }

    /// Use the optional fixed-mirror admission from the server's live
    /// placement recheck. All ordinary constructors retain HOST_KEEP.
    #[allow(clippy::too_many_arguments)]
    pub fn with_seqs_budget(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
        vision: bool,
        seqs: usize,
        mirror: Option<crate::budget::MirrorBudget>,
    ) -> Result<Decoder<'g>> {
        // The q35d dense sidecar carries 64 layers (TODO AR2); every other file the trunk's 40.
        let span = if w.q35d { 0..64 } else { 0..N_LAYER };
        Self::with_layers(
            gpu,
            w,
            ctx,
            eps,
            rope_base,
            timed,
            kv_q8,
            hot,
            vision,
            seqs,
            span,
            mirror,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_layers(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
        vision: bool,
        seqs: usize,
        span: std::ops::Range<usize>,
        mirror: Option<crate::budget::MirrorBudget>,
    ) -> Result<Decoder<'g>> {
        check_layout(ctx, hot, kv_q8, seqs)?;
        if seqs > 2 && vision {
            return Err(gpu::Error::Missing(
                "resident rotation requires text".into(),
            ));
        }
        assert!(
            !w.q35 && !w.q35d || hot == ctx,
            "qwen35: the dense path reads untiered caches only"
        );
        let n_layer = if w.q35d { 64 } else { N_LAYER };
        let free = |b| gpu.free(b);
        let arena = |size| {
            gpu.arena(Heap::Device, size)
                .map(|a| Pending::new(a, |a| free(a.buffer)))
        };
        let mut attn = Pending::new(AttnKernels::new(gpu)?, |a| a.destroy(gpu));
        (attn.win_score, attn.win_deep) = crate::attn::score_win(ctx);
        let mpos = if vision {
            let mut b = Pending::new(gpu.buffer(Heap::Bar, u64::from(ctx) * 16)?, free);
            // SAFETY: nothing runs yet
            for (cell, w) in unsafe { b.bytes_mut() }.chunks_exact_mut(16).enumerate() {
                for a in 0..3 {
                    w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
                }
            }
            attn.set_mrope(gpu, b.addr)?;
            Some(b)
        } else {
            None
        };
        let kv_slots = crate::attn::seq_slots(ctx, hot, seqs);
        if hot < ctx {
            attn.set_hot(gpu, hot, kv_slots)?;
            let bytes = resident_host_bytes(ctx, hot, kv_q8, seqs);
            if let Some(budget) = mirror {
                budget.check(gpu, bytes, vision, seqs)?;
            } else {
                gpu.check_budget(Heap::Host, bytes, HOST_KEEP)?;
            }
        }
        let k = Kernels {
            mv: MatVec::new(gpu)?,
            hc: Hc::new(gpu)?,
            hcf: HcFused::new(gpu)?,
            gdn: GdnKernels::new(gpu)?,
            moe: MoeKernels::new(gpu)?,
            attn: attn.commit(),
            smp: Sampler::new(gpu)?,
            ple: PleKernels::new(gpu)?,
            mtp_in: gpu.kernel("mtp_in", kernels::MTP_IN, 32, &[])?,
            mtp_in35: gpu.kernel("mtp_in35", kernels::MTP_IN35, 32, &[])?,
            mtp_kv35: gpu.kernel("mtp_kv35", kernels::MTP_KV35, 32, &[])?,
            gather: gpu.kernel("gather_rows", kernels::GATHER_ROWS, 32, &[])?,
            nan: gpu.kernel("nan_check", kernels::NAN_CHECK, 32, &[])?,
            plain: crate::plain::Plain::new(gpu, if w.q35d { 20 } else { 8 })?,
            dense: crate::dense::Dense::new(gpu, w.q35d)?,
        };
        let k = Pending::new(k, |k| k.destroy(gpu));
        let mut step = Pending::new(gpu.buffer(Heap::Bar, STEP_BYTES)?, free);
        // TODO R3: the tree words start clean — the conversion fix-up (attn_prep's 24th workgroup)
        // and the tree position reads gate on them, and a fresh buffer is not zeroed.
        unsafe {
            let b = step.bytes_mut();
            b[STEP_COMMIT_MODE as usize..][..4].copy_from_slice(&0u32.to_le_bytes());
            b[STEP_WIN_TREE as usize..][..4].copy_from_slice(&0u32.to_le_bytes());
        }

        // the tree stash is per attention layer: every layer's column 2 writes its own region, or
        // each layer would clobber the previous one's before the [0, 2] fix-up reads it (r3).
        let sz = Sizes::of(w.q35 || w.q35d, w.q35d, ctx, n_layer);
        let total = step_scratch(&sz);
        let mut scratch = arena(total)?;
        let mut a = |n: u64| scratch.alloc(n).map(|s| s.addr);
        let (mut s, ple_win) = Scratch::layout(&sz, true, &mut a)?;

        let geom = if w.q35d {
            crate::gdn::GdnGeom::Q35D
        } else {
            crate::gdn::GdnGeom::Q35
        };
        let n_gdn = (0..n_layer).filter(|&i| !is_attn(i)).count() as u64;
        let mut states = arena(n_gdn * geom.bytes().next_multiple_of(256))?;
        let buffers = || {
            Pending::new(Vec::new(), |v: Vec<Buffer>| {
                v.into_iter().rev().for_each(free)
            })
        };
        let sweep = prefill::sweep::Pool::allocate(gpu, ctx, hot, kv_q8, seqs, vision)?
            .map(|s| Pending::new(s, |s| gpu.free(s.buf)));
        let mut caches = buffers();
        let mut hosts = buffers();
        let mut slotbufs = buffers();
        // one cache: its block on the card and, tiered, its host block
        let nkv = if w.q35d { 4 } else { 2 };
        let mut cache = |caches: &mut Vec<Buffer>| -> Result<AttnCache> {
            let size = AttnCache::bytes_hot_n(ctx, kv_q8, hot, nkv);
            let b = match &sweep {
                Some(pool) if caches.len() < N_LAYER / 4 => {
                    // SAFETY: the decoder (or rollback guard) keeps the owner
                    // alive through the last use of every cache view.
                    unsafe { pool.buf.device_view(caches.len() as u64 * size, size) }
                }
                _ => gpu.buffer(Heap::Device, size)?,
            };
            let mut c = AttnCache {
                ctx,
                base: b.addr,
                q8: kv_q8,
                nkv,
                hot,
                host: 0,
                slots: kv_slots,
                slot: 0,
            };
            caches.push(b);
            if hot < ctx {
                let h = gpu.buffer(Heap::Host, AttnCache::host_bytes(ctx, kv_q8))?;
                c.host = h.addr;
                hosts.push(h);
            }
            if kv_slots != 0 {
                let sb = gpu.buffer(Heap::Device, AttnCache::slot_bytes(ctx, kv_q8, kv_slots))?;
                c.slot = sb.addr;
                slotbufs.push(sb);
            }
            Ok(c)
        };
        let mut layers = Vec::with_capacity(n_layer);
        for il in span.clone() {
            let mixer = if is_attn(il) {
                Mixer::Attn(AttnW::from_weights(w, il), cache(&mut caches)?)
            } else {
                Mixer::Gdn(GdnW::from_weights(w, il), states.alloc(geom.bytes())?.addr)
            };
            let (norm, post) = if w.q35 || w.q35d {
                let d = if w.q35d { 5120 } else { 2048 };
                (
                    Self::q35_vec(w, &format!("blk.{il}.attn_norm.weight"), d),
                    Self::q35_vec(w, &format!("blk.{il}.post_attention_norm.weight"), d),
                )
            } else {
                (0, 0)
            };
            let (moe, ffn) = if w.q35d {
                (MoeW::absent(), crate::q35::DffnW::from_weights(w, il))
            } else {
                (
                    MoeW::from_weights(w, &format!("blk.{il}")),
                    crate::q35::DffnW::absent(),
                )
            };
            layers.push(Layer {
                hc_attn: MixerW::from_weights(w, &format!("blk.{il}.hc_attn")),
                hc_ffn: MixerW::from_weights(w, &format!("blk.{il}.hc_ffn")),
                mixer,
                moe,
                ffn,
                norm,
                post,
            });
        }
        let ple = PleW::from_weights(w);
        let mtp = if w.q35 || w.q35d {
            Self::mtp_absent(ctx)
        } else {
            let eh = w
                .get("blk.40.nextn.eh_proj.weight")
                .unwrap_or_else(|| panic!("blk.40.nextn.eh_proj.weight"));
            assert_eq!(eh.dims, vec![4096, 2048]);
            let f32v = |n: &str, len: u64| {
                let x = w.get(n).unwrap_or_else(|| panic!("{n}"));
                assert_eq!((x.ty, x.dims.clone()), (GgmlType::F32, vec![len]), "{n}");
                x.addr
            };
            let mcache = cache(&mut caches)?;
            Mtp {
                present: true,
                weights: Some(MtpWeights {
                    eh_ty: eh.ty,
                    eh: eh.addr,
                    eh_rb: eh.bytes / eh.dims[1],
                    enorm: f32v("blk.40.nextn.enorm.weight", 2048),
                    hnorm: f32v("blk.40.nextn.hnorm.weight", 8192),
                    hc_attn: MixerW::from_weights(w, "blk.40.hc_attn"),
                    hc_ffn: MixerW::from_weights(w, "blk.40.hc_ffn"),
                    attn: AttnW::from_weights(w, 40),
                    moe: MoeW::from_weights(w, "blk.40"),
                    head: MixerW::from_weights(w, "blk.40.nextn.hc_head"),
                }),
                cache: mcache,
            }
        };
        // verify-window memory: every per-token buffer × MAX_COLS, plus the per-layer commit stores
        let mut total = 0u64;
        Scratch::alloc(&sz, MAX_COLS as u64, &mut |n| {
            total += n.next_multiple_of(256);
            Ok(0)
        })?;
        let store_sz = GdnStore::bytes(w.q35d);
        let store_bytes: u64 = store_sz.iter().map(|b| b.next_multiple_of(256)).sum();
        total += n_gdn * store_bytes + STORE_BYTES;
        let mut wscratch = arena(total)?;
        let ws = Scratch::alloc(&sz, MAX_COLS as u64, &mut |n| {
            wscratch.alloc(n).map(|s| s.addr)
        })?;
        // TODO R3: the tree scratch must be ONE arena. The tree windows stash their column-2 K/V
        // into the window scratch (`ws`), but the `[0, 2]` fix-up can also land on a plain step,
        // which records against the resident scratch (`s`) — whose `tkv` the arena allocated and
        // nothing ever writes, so the repair would read zeros. Point the resident slot at the
        // window one (the resident block goes unused); both record paths then read the same
        // per-layer, double-buffered slots the `STEP_WIN_SLOT` parity indexes. The per-layer
        // offset is added by the recorders (`decode/window.rs`, `decode/step.rs`).
        s.attn.tkv = ws.attn.tkv;
        let mut gdn_stores = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            gdn_stores.push(if is_attn(il) {
                None
            } else {
                Some(GdnStore {
                    raw: wscratch.alloc(store_sz[0])?.addr,
                    qkv: wscratch.alloc(store_sz[1])?.addr,
                    ba: wscratch.alloc(store_sz[2])?.addr,
                })
            });
        }
        let ple_store = wscratch.alloc(STORE_BYTES)?.addr;
        let slot_readback = if sweep.is_some()
            && !slotbufs.is_empty()
            && std::env::var("CRIMSON_EK_SLOT_REUSE").as_deref() == Ok("1")
        {
            let bytes = 4 * slotbufs.len() as u64;
            let buffer = Pending::new(gpu.buffer(Heap::Host, bytes)?, free);
            eprintln!("engine: slot readback reserved bytes={bytes}");
            Some(buffer)
        } else {
            None
        };
        #[cfg(feature = "multi-gpu")]
        let stage = multi::Stage::new(gpu, span)?;
        let d = Decoder {
            #[cfg(feature = "multi-gpu")]
            stage,
            slot_readback: slot_readback.map(|b| std::cell::RefCell::new(b.commit())),
            mpos: mpos.map(Pending::commit),
            mpos_tail: (0, 0),
            image_prompt: false,
            gpu,
            k: k.commit(),
            layers,
            head: HeadW::from_weights(w),
            ple,
            s,
            ple_win,
            eps,
            rope_base,
            ctx,
            kv_q8,
            kv_hot: hot,
            host_cache: HostCacheMemory::new(
                hosts.iter().map(|b| b.size).sum::<u64>() * seqs as u64,
            ),
            prompt_only: mirror.is_some_and(|m| m.checkpoints != 0),
            fixed_stage: None,
            fixed_heap_keep: mirror.map_or(0, |m| m.heap_floor),
            hosts: hosts.commit(),
            host_spare: Vec::new(),
            packed_spare: Vec::new(),
            packed_prefix: 0,
            park_keep: HOST_KEEP,
            tier: Default::default(),
            kv_slots,
            slotbufs: slotbufs.commit(),
            // the maps are emptied by the first submission
            slot_top: [u32::MAX; 2],
            step: step.commit(),
            scratch: scratch.commit(),
            states: states.commit(),
            caches: caches.commit(),
            sweep: sweep.map(Pending::commit),
            cmd: None,
            timed,
            span: false,
            skip: std::env::var("DECODE_SKIP").unwrap_or_default(),
            snap: None,
            #[cfg(feature = "qsa-trace")]
            qsa: None,
            sections: Vec::new(),
            res_final: 0,
            mtp,
            mtp_full_cell: std::env::var("MTP_FULL_CELL").is_ok_and(|v| v == "1"),
            cmd_mtp: None,
            ws,
            wscratch: wscratch.commit(),
            wide: None,
            gdn_stores,
            ple_store,
            cmd_win: [None, None, None, None],
            cmd_winq: [None, None, None, None],
            commit: 0,
            commit_tree: false,
            commit_path: [0; MAX_COLS],
            tree_slot: 0,
            awaiting: 0,
            host: HostTimes::default(),
            elog: None,
            elog_spare: None,
            win_last: (0, 0),
            cmd_flush: None,
            h_src: HSrc::Zero,
            win_pos: 0,
            mtp_pos: 0,
            cmd_draft: HashMap::new(),
            cmd_quiet: None,
            short: None,
            slots: Vec::new(),
            slot_free: Vec::new(),
            pf: None,
            prompt_rows: prompt_rows::Storage::new(gpu, kv_q8, timed, vision, seqs),
            pf_pool: prefill::commands::Pool::configured(gpu),
            replica: None,
            pf_last: (0, 0),
            ahead: Vec::new(),
            trace: Default::default(),
            pf_sel: None,
            split: None,
            seats: Vec::new(),
            homes: Vec::new(),
            seat: 0,
            pair: None,
            pair_idle: Vec::new(),
            step_first: None,
            q35: w.q35,
            q35d: w.q35d,
            n_layer,
            mtp35: None,
            out_norm: if w.q35 || w.q35d {
                Self::q35_vec(w, "output_norm.weight", if w.q35d { 5120 } else { 2048 })
            } else {
                0
            },
        };
        let d = pending::initialize(d, seqs)?;
        let Some(m) = mirror else { return Ok(d) };
        let mut d = Pending::new(d, Decoder::destroy);
        d.host_cache.budget_bytes =
            Some(d.host_cache.resident_kv_bytes + m.checkpoints + m.staging);
        if d.prompt_only {
            let size = d.checkpoint_bytes();
            if size * seqs as u64 != m.checkpoints {
                return Err(gpu::Error::Missing(
                    "prompt checkpoint layout changed".into(),
                ));
            }
            // These fixed buffers are included in both load peaks. Any
            // further allocations retain the ordinary HOST_KEEP checks.
            for _ in 0..seqs {
                let buf = d.cache_buffer(size)?;
                d.slot_free.push(buf);
            }
            if m.staging != 0 {
                d.fixed_stage = Some(d.cache_buffer(m.staging)?);
            }
        }
        Ok(d.commit())
    }
}
