use super::*;
impl<'g> Decoder<'g> {
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.logits - self.scratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}
