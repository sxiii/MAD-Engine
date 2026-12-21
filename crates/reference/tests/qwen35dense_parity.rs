//! Free-running logits parity of the AREX-2 (`qwen35` dense) CPU reference against llama.cpp
//! (TODO AR1).
//!
//! `tools/tensor-dump/tensor-dump-rdna3` (built against `~/llama.cpp-rdna3`, CPU backend) writes
//! `logits.bin` for a token list; the reference replays the same ids and compares distributions.
//! Skipped unless `MAD_ENGINE_AREX2` points at the AREX-2 GGUF **and** the tool binary exists.
//! Same gate as QM2: the distribution (KL < 2.5e-2); top-1 is printed, not asserted — near-tied
//! logits under IQ4_XS rounding noise may take different branches.
use reference::dump;
use reference::qwen35dense::{Q35DOpts, Q35DReference, Q35DState};
use std::path::{Path, PathBuf};
use std::process::Command;

const PROMPTS: &[(&str, &[u32])] = &[
    ("abc", &[148489, 26125, 7921, 11]),
    (
        "cjk",
        &[105315, 101339, 106648, 101432, 3929, 101297, 101310, 101299],
    ),
];

fn paths() -> Option<(PathBuf, PathBuf)> {
    let mp = std::env::var("MAD_ENGINE_AREX2").ok()?;
    let mp = PathBuf::from(mp);
    let tool =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump-rdna3");
    (mp.exists() && tool.exists()).then_some((mp, tool))
}

#[test]
fn qwen35dense_logits_match_llama_cpp_cpu() {
    let Some((mp, tool)) = paths() else {
        return eprintln!("model or tensor-dump-rdna3 absent, skipped");
    };
    let w = model::qwen35::open_dense(&mp).expect("qwen35 dense weights");
    let r = Q35DReference::new(
        &w,
        Q35DOpts {
            act: reference::ops::Act::LlamaCpu,
        },
    );
    let mut failures: Vec<String> = Vec::new();
    for (name, ids) in PROMPTS {
        let out = std::env::temp_dir().join(format!("td-q35d-{name}"));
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
            let mut stt = Q35DState::new(&w);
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
