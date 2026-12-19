//! MAD_KTRACE's window report (TODO DC1): the NaN flags, the frozen-head dumps and the residual /
//! logits / PLE probe after a verify window has run — kept apart from [`super::window`] so that
//! file stays within its line budget.

use super::*;

impl<'g> Decoder<'g> {
    /// Prints the MAD_KTRACE window report. The run has completed and the GPU is idle here.
    pub(super) fn ktrace_window(&mut self, cols: usize, pos: u32, quiet: bool, res: u64) {
        // MAD_KTRACE: per-buffer NaN flag (nan_check.comp): the lowest tag whose buffer held a
        // NaN — the first checkpoint at which the poison showed up. Also covers the quiet
        // prefill windows: if one of those is already NaN, the poison predates this window.
        let flags = {
            // SAFETY: the run completed; the GPU is idle here.
            let b = unsafe { self.step.bytes_mut() };
            let o = STEP_NANCHK as usize;
            let mut f = [u32::MAX; 32];
            for (i, w) in f.iter_mut().enumerate() {
                *w = u32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap());
            }
            f
        };
        // MAD-FWSP: the frozen heads of layer-0-side-0's xn and residual (see record_window)
        {
            // SAFETY: the run completed; the GPU is idle here.
            let b = unsafe { self.step.bytes_mut() };
            let dump = |name: &str, off: usize| {
                let xs: Vec<f32> = b[off..off + 4096]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let run = xs.iter().take_while(|x| x.is_nan()).count();
                let fin = xs.iter().filter(|x| x.is_finite()).count();
                eprintln!(
                    "nan_freeze {name}: leading_nan={run} finite={}/1024 first_nonfinite={:?} head={:?}",
                    fin,
                    xs.iter().position(|x| !x.is_finite()),
                    &xs[..xs.len().min(8)],
                );
            };
            dump("hc_xn", STEP_NANCHK as usize + 128);
            dump("res_in", STEP_NANCHK as usize + 128 + 4096);
        }
        let res_desc = |t: u32, head: u32| match t {
            u32::MAX => "clean".to_string(),
            x if x == head => "NaN after the HEAD mixer".to_string(),
            x => format!("NaN after layer {} side {}", x / 2, x % 2),
        };
        let mixed = |t: u32| {
            if t == u32::MAX {
                "clean".to_string()
            } else {
                format!(
                    "NaN in the mixer input of layer {} side {} (side 0: to gdn/attn, side 1: to moe)",
                    t / 2,
                    t % 2
                )
            }
        };
        let out = |t: u32| {
            if t == u32::MAX {
                "clean".to_string()
            } else {
                format!("NaN in the mixer OUT of layer {} side {}", t / 2, t % 2)
            }
        };
        let state = |t: u32| {
            if t == u32::MAX {
                "clean".to_string()
            } else {
                format!("NaN in the state of GDN layer {t} (pre-poisoned!)")
            }
        };
        let chain = |t: u32, name: &str| {
            if t == u32::MAX {
                "clean".to_string()
            } else {
                format!("NaN in {name} of layer {} side {}", t / 2, t % 2)
            }
        };
        let gamma = |t: u32, head: u32| match t {
            u32::MAX => "clean".to_string(),
            x if x == head => "NaN in a mixer gamma (hc-norm weight, HEAD)".to_string(),
            x => format!(
                "NaN in the gamma (hc-norm weight) of layer {} side {}",
                x / 2,
                x % 2
            ),
        };
        eprintln!(
            "nan_first window cols={cols} pos={pos} quiet={quiet}: res={} | mixed={} | out={} | gdn_state={} | xn={} | li={} | lo={} | g={} | gamma={}",
            res_desc(flags[0], 80),
            mixed(flags[1]),
            out(flags[2]),
            state(flags[3]),
            chain(flags[4], "hc xn (norm out)"),
            chain(flags[5], "hc li (down out)"),
            chain(flags[6], "hc lo (act out)"),
            chain(flags[7], "hc g (up out)"),
            gamma(flags[8], 80),
        );
        // MAD-FWSP: the first bad element index per slot (nan_check word slot+16)
        let ix = |s: usize| {
            if flags[16 + s] == u32::MAX {
                "-".to_string()
            } else {
                flags[16 + s].to_string()
            }
        };
        eprintln!(
            "nan_idx window pos={pos}: res={} mixed={} out={} gdn={} xn={} li={} lo={} g={} gamma={}",
            ix(0),
            ix(1),
            ix(2),
            ix(3),
            ix(4),
            ix(5),
            ix(6),
            ix(7),
            ix(8),
        );
        if !quiet {
            // MAD_KTRACE: residual vs logits vs PLE statistics on the first sampled windows —
            // the prefill's quiet windows must not consume the probe budget.
            self.nan_probe("window", res, STEP_WIN_PLE);
        }
    }
}
