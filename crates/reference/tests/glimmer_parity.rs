//! Logits parity of the Muse Glimmer CPU reference against llama.cpp CPU (MG2).
//!
//! `tools/tensor-dump/tensor-dump-glimmer` (built against `~/ai-models/llama.cpp`, the tree
//! that knows the `inkling2` pre-tokenizer; `n_gpu_layers` defaults to 0, i.e. the CPU
//! backend) writes `logits.bin` for a token list; the reference
//! replays the same ids and compares distributions. Skipped unless `MAD_ENGINE_GLIMMER`
//! points at the Glimmer GGUF **and** the tool binary exists.
//! Same gate as QM2/AR1: the distribution (KL < 2.5e-2); top-1 is printed, not asserted —
//! near-tied logits under Q4_K rounding noise may take different branches.
use reference::dump;
use reference::glimmer::{GlimmerOpts, GlimmerReference, GlimmerState};
use reference::ops::Act;
use std::path::{Path, PathBuf};
use std::process::Command;

// Token ids decoded from the pinned GGUF's byte-level vocab (see tests/glimmer_smoke.rs).
const PROMPTS: &[(&str, &[u32])] = &[
    ("hello", &[200000, 19873, 3817]),
    ("capital", &[200000, 954, 7963, 323, 11698, 373]),
    ("code", &[200000, 14899, 3081, 504, 367, 105]),
];

fn paths() -> Option<(PathBuf, PathBuf)> {
    let mp = std::env::var("MAD_ENGINE_GLIMMER").ok()?;
    let mp = PathBuf::from(mp);
    let tool =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump-glimmer");
    (mp.exists() && tool.exists()).then_some((mp, tool))
}

#[test]
fn glimmer_logits_match_llama_cpp_cpu() {
    let Some((mp, tool)) = paths() else {
        return eprintln!("model or tensor-dump-glimmer absent, skipped");
    };
    let w = model::glimmer::open(&mp).expect("glimmer weights");
    let r = GlimmerReference::new(
        &w,
        GlimmerOpts {
            act: Act::LlamaCpu,
        },
    );
    let mut failures: Vec<String> = Vec::new();
    for (name, ids) in PROMPTS {
        let out = std::env::temp_dir().join(format!("td-glimmer-{name}"));
        let _ = std::fs::remove_dir_all(&out);
        let list: Vec<String> = ids.iter().map(u32::to_string).collect();
        let st = Command::new(&tool)
            .arg("-m")
            .arg(&mp)
            .arg("-o")
            .arg(&out)
            .arg("-t")
            .arg(list.join(","))
            .arg("--threads")
            .arg("8")
            .output()
            .expect("run tensor-dump");
        assert!(
            st.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let t = dump::read(out.join("logits.bin")).expect("logits.bin");
        let ours = {
            let mut stt = GlimmerState::new(&w);
            r.logits(&mut stt, ids)
        };
        // llama.cpp writes every position; compare the last
        let nv = w.cfg.vocab;
        let last = &t.f[(t.ne[1] as usize - 1) * nv..];
        let d = dump::diff(&ours, last);
        let kl = dump::kl_logits(&ours, last);
        let top = dump::argmax(&ours) == dump::argmax(last);
        println!(
            "{name}: max_abs {:.3e} kl {kl:.3e} top1_agree {top}",
            d.max_abs
        );
        if kl >= 2.5e-2 {
            failures.push(format!("{name}: kl {kl:.3e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
