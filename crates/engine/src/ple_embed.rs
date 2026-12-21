//! The token-embedding dispatch of [`crate::ple::PleKernels`], split out to keep `ple.rs` under the
//! line limit (TODO lint-lines): one row of `token_embd` per column, dequantised into the four
//! residual streams. Three quant layouts: Q5_K (`embed.comp`), the MAD-FWSP AQ format (bits spec
//! constant), and Q4_K (`embed_q4k.comp`, the Qwen3.6 IQ4_XS file).

use crate::ple::{EmbedAqArgs, EmbedArgs, PleKernels, PleW};
use crate::sample::N_VOCAB;
use gguf::GgmlType;
use gpu::Recorder;

impl PleKernels {
    /// Records `res` [4 × 2048] = 4 copies of the embedding of the token in word 1 of `step`.
    pub fn record_embed(&self, r: &mut Recorder<'_>, w: &PleW, step: u64, res: u64) {
        self.record_embed_cols(r, w, step, res, 1)
    }

    /// [`PleKernels::record_embed`] for `cols` columns: the token of column c is word 1 + c of `step`,
    /// `res` is [cols][4 × 2048].
    pub fn record_embed_cols(
        &self,
        r: &mut Recorder<'_>,
        w: &PleW,
        step: u64,
        res: u64,
        cols: u32,
    ) {
        if w.emb_ty == GgmlType::IQ4_XS {
            // the `qwen35` dense path (AREX-2, TODO AR2): IQ4_XS at 5120, one stream
            r.dispatch(
                &self.embed_iq4_xs,
                [20, cols, 1],
                &EmbedArgs {
                    step,
                    emb: w.emb,
                    res,
                    rows: N_VOCAB,
                },
            );
            return;
        }
        if w.emb_ty == GgmlType::Q4_K {
            r.dispatch(
                &self.embed_q4k,
                [8, cols, 1],
                &EmbedArgs {
                    step,
                    emb: w.emb,
                    res,
                    rows: N_VOCAB,
                },
            );
            return;
        }
        if matches!(w.emb_ty, GgmlType::AQ4 | GgmlType::AQ8) {
            let kern = if w.emb_ty == GgmlType::AQ8 {
                &self.embed_aq8
            } else {
                &self.embed_aq
            };
            r.dispatch(
                kern,
                [8, cols, 1],
                &EmbedAqArgs {
                    step,
                    emb: w.emb,
                    res,
                    row_bytes: w.emb_rb as u32,
                    rows: N_VOCAB,
                    pad1: 0,
                    pad2: 0,
                },
            );
        } else {
            r.dispatch(
                &self.embed,
                [8, cols, 1],
                &EmbedArgs {
                    step,
                    emb: w.emb,
                    res,
                    rows: N_VOCAB,
                },
            );
        }
    }
}
