//! Shared scratch and total device memory for the decode plan.
use super::*;

pub(super) fn step_scratch(sz: &Sizes) -> u64 {
    let mut sizes: Vec<u64> = Vec::new();
    sizes.extend(HcFusedScratch::BYTES);
    sizes.extend(sz.gdn);
    sizes.extend(sz.ab);
    sizes.extend(MoeScratch::BYTES);
    sizes.extend(sz.ffn);
    sizes.extend([
        8192 * 4,
        8192 * 4,
        sz.d,
        16,
        16,
        sz.d,
        PleScratch::BYTES[0],
        PleScratch::BYTES[1],
        N_VOCAB as u64 * 4,
        cand_bytes(N_VOCAB),
        WIN_BYTES,
        8192 * 4,
        8192 * 4,
        4 * 4096 * 4,
    ]);
    sizes.extend(HcScratch::BYTES);
    sizes.iter().map(|s| s.next_multiple_of(256)).sum()
}

/// Requested bytes for the shared decoder and its resident seats prior to
/// prefill, shortlist and host checkpoint allocations (text worker).
pub fn text_buffers(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<u64> {
    check_layout(ctx, hot, q8, seqs)?;
    let seats = seqs as u64;
    let n = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    let slots = crate::attn::seq_slots(ctx, hot, seqs);
    let mut cache = AttnCache::bytes_hot(ctx, q8, hot);
    if slots > 0 {
        cache += AttnCache::slot_bytes(ctx, q8, slots);
    }
    let stores: u64 = GdnStore::BYTES
        .iter()
        .map(|b| b.next_multiple_of(256))
        .sum();
    let mut seat = n * (GdnState::BYTES.next_multiple_of(256) + stores)
        + STORE_BYTES
        + (N_LAYER as u64 - n + 1) * cache;
    if seqs > 1 {
        seat += seat::HOME
            .iter()
            .map(|b| b.next_multiple_of(256))
            .sum::<u64>();
    }
    let overflow = || gpu::Error::Missing("resident buffer size overflow".into());
    let sz = Sizes::of(false, false, ctx, N_LAYER);
    let mut total = seats
        .checked_mul(seat)
        .and_then(|v| v.checked_add(STEP_BYTES + step_scratch(&sz)))
        .ok_or_else(overflow)?;
    Scratch::alloc(&sz, MAX_COLS as u64, &mut |size| {
        total = total
            .checked_add(size.next_multiple_of(256))
            .ok_or_else(overflow)?;
        Ok(0)
    })?;
    let tail = Decoder::sweep_extra(ctx, hot, q8, seqs)?;
    total
        .checked_add(resident_host_bytes(ctx, hot, q8, seqs))
        .and_then(|n| n.checked_add(tail))
        .ok_or_else(overflow)
}