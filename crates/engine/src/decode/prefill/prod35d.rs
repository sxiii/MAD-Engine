//! The row-split product of the `qwen35` dense prefill (TODO AR2): a [`Prod`] whose decoded weight
//! tiles would outgrow the scratch (`w35`) decodes and multiplies in row chunks — the FFN's
//! 17408-row gate / up and 17408-wide down, the GDN's 10240-row qkv and the attention's 12288-row
//! q included. Fixed-block weight formats address row `r0` at `w + r0 · rb`, so a chunk is just the
//! same product on a slice of the rows; the shared scratch serialises the chunks behind a barrier.

use super::*;

impl<'g> Decoder<'g> {
    /// Rows of one chunk of a `k`-wide product within the [`w35`] scratch.
    fn chunk_rows35d(g: &Gemm, k: u32, rows: u32) -> u32 {
        let per = 2u64 * u64::from(k) * (if g.split { 2 } else { 1 });
        let ch = (w35(g.split) / per) as u32 / 64 * 64;
        ch.max(64).min(rows)
    }

    /// [`Decoder::pf_dec`] + [`Decoder::pf_mul`] of `p`, its weight rows in chunks that fit the
    /// decode scratch, each chunk's product writing its slice of `c` (`cs` floats per token). The
    /// caller leaves `p.x16` ready behind a barrier; ends with the last chunk's `c` write.
    pub(super) fn pf_prod_rowed(&self, r: &mut Recorder<'g>, pf: &Prefill, p: &Prod, n: u32) {
        let ch = Self::chunk_rows35d(&pf.gemm, p.k, p.rows);
        let mut r0 = 0u32;
        loop {
            let rows = ch.min(p.rows - r0);
            let cp = Prod {
                role: p.role,
                ty: p.ty,
                w: p.w + u64::from(r0) * p.rb,
                k: p.k,
                rb: p.rb,
                rows,
                wt: p.wt,
                x16: p.x16,
                x16_lo: p.x16_lo,
                x32: p.x32,
                xs: p.xs,
                c: p.c + u64::from(r0) * 4,
                cs: p.cs,
            };
            self.pf_dec(r, pf, &cp);
            r.barrier(); // the product reads the tiles this decode writes
            self.pf_mul(r, pf, &cp, n);
            r0 += rows;
            // the next decode (this product's next chunk, or the next product's first — they all
            // share the `w35` scratch) overwrites the tiles this product reads
            r.barrier();
            if r0 >= p.rows {
                return;
            }
        }
    }
}
