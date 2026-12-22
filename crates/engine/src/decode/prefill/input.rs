//! Upload text and per-round positions before recording the next chunk.
use super::*;

impl Prefill {
    pub(super) fn stage_text(&mut self, toks: &[u32], pos: u32, n: u32, ples: &[f32]) {
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.pstep.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        // TODO R3: prefill is never the tree — the tree marker and the commit mode are off
        // (the attention kernels and the fix-up workgroup read them from here).
        let o = STEP_WIN_TREE as usize;
        b[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
        let o = STEP_COMMIT_MODE as usize;
        b[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
        // padding: the last token again, with an all-zero PLE row
        let last = *toks.last().unwrap();
        for i in 0..n as usize {
            let t = toks.get(i).copied().unwrap_or(last);
            b[4 + 4 * i..8 + 4 * i].copy_from_slice(&t.to_le_bytes());
        }
        for rb in 0..n.div_ceil(att_round()) {
            let o = (self.a.rounds - self.a.step + 16 * rb as u64) as usize;
            b[o..o + 4].copy_from_slice(&(pos + rb * att_round()).to_le_bytes());
        }
        let cap = borrow::ple_cap(pf_batch()) as usize;
        self.stage_rows(n.min(cap as u32), &ples[..ples.len().min(cap * 2048)]);
    }
    pub(super) fn stage_rows(&mut self, n: u32, ples: &[f32]) {
        // SAFETY: the previous submission has completed before the CPU writes.
        let e = unsafe { self.ple_emb.bytes_mut() };
        // SAFETY: plain f32 → bytes
        e[..ples.len() * 4].copy_from_slice(unsafe {
            std::slice::from_raw_parts(ples.as_ptr() as *const u8, ples.len() * 4)
        });
        e[ples.len() * 4..n as usize * 2048 * 4].fill(0);
    }
}
