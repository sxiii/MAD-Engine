//! How the engine thread is set up.

use crate::tower::VisionOptions;
use engine::spec;
use std::sync::Arc;
use std::time::Duration;

pub struct Options {
    /// Last load hit the device or host budget. Cleared on the next successful load.
    pub(crate) load_refused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) snapshot: Option<super::snapshot::Snapshot>,
    /// Conversations kept across restarts (`--disk-cache`).
    pub(crate) disk_requested: bool,
    pub(crate) disk: Option<super::disk::Disk>,
    pub resources: crate::engine_worker::resources::Shared,
    pub worker_epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub chunk: std::sync::Arc<std::sync::atomic::AtomicU32>,
    pub batch: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Cells of a sequence: up to 131072 on the card or more (tiered K/V cache) — with several resident
    /// sequences what each of them has (`engine::decode::seq_room`).
    pub ctx: u32,
    /// Cells per K/V plane on the card (`ctx`, or the ring of a tiered cache).
    pub hot: u32,
    /// Resident sequences (TODO MA2): conversations kept on the card side by side; 1 = one, the
    /// others wait in host memory.
    pub seqs: usize,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Promote prompts longer than this many tokens to depth 3 (TODO I2: the 2026-12-19 same-build
    /// A/B measured +5.6 % / +4.0 % on long80k / long128k and −4.1 % on the short patch replies, so
    /// only the long class is promoted); 0 = off, the serving default. The tokens cannot move — the
    /// acceptance rule is depth-independent.
    pub depth_long: usize,
    /// TODO R3: verify the MTP drafts as the tree window `[id, d1, d1', d2]` (`--spec-tree`, off by
    /// default — the tree kernels land with P2/P3): a rejected draft 1 converts into two tokens
    /// (+3.54 % committed tokens per round, step 14). Needs `--spec 2`; the produced tokens are
    /// plain's token for token.
    pub tree: bool,
    /// Try the XTX solo profile at load time, after mandatory allocations.
    pub(crate) auto_solo: bool,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Number of parked conversations and their shared byte budget.
    pub park: usize,
    pub park_budget: u64,
    /// All host KV and checkpoint buffers, including spares and temporary overlap.
    pub host_cache_budget: Option<u64>,
    /// Number of trunk blocks with routed experts in host memory.
    pub host_expert_layers: usize,
    /// LoRA adapter GGUF applied on top of the model (`--lora`); `None` = the plain model.
    pub lora: Option<std::path::PathBuf>,
    /// Teacher MTP sidecar GGUF of the `qwen35` dense path (`--mtp-sidecar`, TODO AR3); `None` =
    /// plain decoding (the q35 guard forces `--spec` off without it).
    pub mtp_sidecar: Option<std::path::PathBuf>,
    pub placement: super::placement::Placement,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Parity tests only: the token IDs of every answer, which are its text.
    pub token_log: Option<std::path::PathBuf>,
    /// Write the expert-heat profile (pick counts per layer and expert, sampled every 8th window)
    /// to this file at shutdown; `None` = off.
    pub expert_heat: Option<std::path::PathBuf>,
    /// Append one JSON line per expert-sampled window (position, distinct experts per layer,
    /// window and round times) to this file — the per-window log of TODO O2; `None` = off.
    pub expert_windows: Option<std::path::PathBuf>,
    pub(crate) test_schedule: bool,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
    /// The control center's shared state (TODO U1); `None` = no HUD. The worker reports its phase,
    /// the tokens it produces and the last request into it.
    pub hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
}

impl Options {
    /// The depth one request runs at (TODO I2): a prompt longer than `depth_long` tokens is promoted
    /// to depth 3, every other prompt — and every server with `depth_long` 0 — keeps `depth`. Only
    /// promotes when speculation is on: `--spec 0` means plain decoding, and the flag does not
    /// override an explicit off. A margin-gated base keeps its gate, extended by the call-margins
    /// third threshold (2.0): step 3 of card-20261219 meant to measure exactly that arm but ran
    /// `--spec 3` alone, which silently drops the two default margins and runs Fixed(3) — both
    /// arms were the same configuration (margins: null in both env rows). Replaying that Fixed(3)
    /// round log through the gate puts Margins3([0.5, 1, 2]) ≈ +1 % over Fixed(3) pooled on the
    /// long classes, so the promotion carries the gate instead of discarding it. An ungated base
    /// (`--no-margins`) still promotes to Fixed(3), as asked.
    pub(crate) fn depth_for(&self, prompt_tokens: usize) -> spec::Depth {
        if self.depth_long > 0 && self.depth.drafts() > 0 && prompt_tokens > self.depth_long {
            match self.depth {
                spec::Depth::Margins([a, b]) => spec::Depth::Margins3([a, b, 2.0]),
                spec::Depth::MarginsA([a, b]) => spec::Depth::Margins3A([a, b, 2.0]),
                spec::Depth::Margins3(_) | spec::Depth::Margins3A(_) => self.depth,
                _ => spec::Depth::Fixed(3),
            }
        } else {
            self.depth
        }
    }

    pub(crate) fn describe_sequences(&self, out: &mut serde_json::Value) {
        use serde_json::json;
        out["seq_ctx"] = json!(self.ctx);
        out["total_ctx"] = json!(u64::from(self.ctx) * self.seqs as u64);
        out["max_decode_width"] = json!(self.seqs.min(2));
        out["experimental_seqs"] = json!(self.seqs > 2);
    }

    pub(crate) fn side_enabled(&self) -> bool {
        self.seqs == 1
            && self.kv_q8
            && self.vision.is_none()
            && std::env::var("AMD_H20_SIDE").as_deref() == Ok("1")
    }

    // Explicit W12 may use a second seat or a loaded projector. A manual
    // expert split is fixed even when the automatic planner is disabled.
    pub(super) fn allow_wide(&self) -> bool {
        matches!(self.seqs, 1 | 2)
            && self.kv_q8
            && self.host_expert_layers == 0
            && !self.placement.enabled()
            && self.depth.drafts() > 0
            && self.suffix.is_some()
    }

    pub(crate) fn solo_candidate(&self) -> bool {
        self.seqs == 1
            && self.kv_q8
            && self.ctx <= 262144
            && self.host_expert_layers == 0
            && !self.placement.enabled()
            && self.vision.is_none()
            && !self.side_enabled()
            && self.depth == spec::Depth::SERVING
            && self.suffix.is_some_and(|s| s.marks.is_some())
    }

    pub(super) fn request_depth(
        &self,
        side: bool,
        wide: bool,
        stops: bool,
        prompt_tokens: usize,
    ) -> spec::Depth {
        if side {
            spec::Depth::Off
        } else if wide && !stops {
            spec::Depth::XTX_SOLO
        } else {
            self.depth_for(prompt_tokens)
        }
    }

    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            snapshot: None,
            disk_requested: false,
            disk: None,
            shutdown: Default::default(),
            chunk: Default::default(),
            batch: Default::default(),
            resources: Default::default(),
            worker_epoch: Default::default(),
            load_refused: Default::default(),
            ctx: 131072,
            hot: engine::attn::kv_hot(131072, true),
            seqs: 1,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            depth_long: 0,
            tree: false,
            auto_solo: false,
            suffix: None,
            shortlist: 40960,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            park: spec::Config::PARK,
            park_budget: spec::Config::PARK_BUDGET,
            host_cache_budget: None,
            host_expert_layers: 0,
            lora: None,
            mtp_sidecar: None,
            placement: Default::default(),
            round_log: None,
            token_log: None,
            expert_heat: None,
            expert_windows: None,
            test_schedule: false,
            vision: None,
            turn_start: None,
            system_role: None,
            hud: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spec::Depth;

    #[test]
    fn auto_depth_requires_a_wide_window_and_keeps_stop_accounting() {
        let options = Options::serving();
        assert_eq!(
            options.request_depth(false, true, false, 0),
            Depth::XTX_SOLO
        );
        assert_eq!(options.request_depth(false, true, true, 0), Depth::SERVING);
        assert_eq!(
            options.request_depth(false, false, false, 0),
            Depth::SERVING
        );
        assert_eq!(options.request_depth(true, true, false, 0), Depth::Off);
    }

    #[test]
    fn wide_requires_unpinned_q8_speculation() {
        let mut opt = Options::serving();
        assert!(!opt.allow_wide());
        opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
        for n in 1..=5 {
            opt.seqs = n;
            assert_eq!(opt.allow_wide(), n <= 2);
        }
        opt.seqs = 2;
        opt.host_expert_layers = 1;
        assert!(!opt.allow_wide());
        opt.host_expert_layers = 0;
        opt.placement.cap = Some(1024);
        assert!(!opt.allow_wide());
        opt.placement.cap = None;
        opt.kv_q8 = false;
        assert!(!opt.allow_wide());
        opt.kv_q8 = true;
        opt.depth = Depth::Off;
        assert!(!opt.allow_wide());
    }

    #[test]
    fn incompatible_profiles_keep_their_decoder() {
        let mut opt = Options::serving();
        assert!(!opt.solo_candidate());
        opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
        assert_eq!(opt.solo_candidate(), !opt.side_enabled());
        opt.seqs = 2;
        assert!(!opt.solo_candidate());
        opt.seqs = 1;
        opt.kv_q8 = false;
        assert!(!opt.solo_candidate());
        opt.kv_q8 = true;
        opt.ctx = 524288;
        assert!(!opt.solo_candidate());
        opt.ctx = 131072;
        opt.host_expert_layers = 2;
        assert!(!opt.solo_candidate());
        opt.host_expert_layers = 0;
        opt.depth = Depth::Off;
        assert!(!opt.solo_candidate());
    }
}
