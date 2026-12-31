use super::*;
impl<'g> Decoder<'g> {
    /// Whether a chunk of `n` tokens at `pos` fits: its padding to 64 tokens must end inside the context.
    pub fn prefill_fits(&self, pos: u32, n: u32) -> bool {
        !gpu::window_prefill()
            && (1..=pf_batch()).contains(&n)
            && (n <= pf_max() || self.pf_sel.is_none())
            && pos as u64 + n.next_multiple_of(64) as u64 <= self.ctx as u64
    }

    /// Whether a chunk with MTP cells can start at `pos`: the hidden row of `pos - 1` is at hand (empty
    /// sequence, a plain step or a chunk came last) and the MTP cache holds exactly the cells before `pos`.
    pub fn prefill_ready(&self, pos: u32) -> bool {
        self.awaiting == 0
            && self.commit == 0
            && self.step_first != Some(pos)
            && self.mtp_pos == pos
            && match self.h_src {
                HSrc::Zero => pos == 0,
                HSrc::Plain { next } | HSrc::Chunk { next } => next == pos,
                _ => false,
            }
    }

    /// Reads `h_nextn` [8192] of token `col` of the last prefill chunk.
    pub fn prefill_residual(&self, col: u32) -> Result<Vec<f32>> {
        let pf = self.pf.as_ref().expect("no prefill yet");
        assert!(col < self.pf_last.0);
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &pf.buf,
            self.pf_last.1 + col as u64 * 8192 * 4 - pf.buf.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// The routed experts' ids and weights the last recorded prefill layer's route kernel picked
    /// for `token`: the family scratch keeps one layer's route output, so this reads the last
    /// layer the chunk ran (the QM3 routing bisection, tests/q35_prefill.rs).
    pub fn prefill_route(&self, token: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let pf = self.pf.as_ref().expect("no prefill yet");
        let (s, _) = moe_s(pf.a.fam, pf_max() as u64, pf.a.wbig, pf.exp_split);
        let mut ids = vec![0u8; 32];
        let mut wts = vec![0u8; 32];
        self.gpu
            .download(&pf.buf, s.ids + token as u64 * 32 - pf.buf.addr, &mut ids)?;
        self.gpu
            .download(&pf.buf, s.wts + token as u64 * 32 - pf.buf.addr, &mut wts)?;
        Ok((
            ids.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            wts.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ))
    }

    /// Allocates the prefill scratch before the first chunk: a server's VRAM use is then fixed once it is loaded, and a card without room for
    /// it fails the load (`OutOfBudget`) instead of the first long prompt.
    pub fn prefill_alloc(&mut self) -> Result<()> {
        if gpu::window_prefill() {
            return Err(gpu::Error::Missing(
                "bulk prefill disabled, use text generation with quiet windows".into(),
            ));
        }
        if self.pf.is_none() {
            self.pf = Some(Box::new(if self.q35d {
                Prefill::new35d(self.gpu, self.ctx)?
            } else {
                Prefill::new(self.gpu, self.ctx, self.kv_hot().unwrap_or(0))?
            }));
        }
        Ok(())
    }
}
