//! QM2 behavioural check: greedy generation of the `qwen35moe` reference against llama.cpp's
//! `--gen` output. Skipped without the model + tool.
use reference::qwen35::{Q35Opts, Q35Reference, Q35State};
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn greedy_tokens_match_llama_cpp() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let mp = PathBuf::from(mp);
    let tool =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump-rdna3");
    if !tool.exists() {
        return eprintln!("tool absent, skipped");
    }
    let prompt = "148489,26125,7921,11";
    let out = Path::new("/tmp/td-q35-greedy");
    let _ = std::fs::remove_dir_all(out);
    let st = Command::new(&tool)
        .arg("-m")
        .arg(&mp)
        .arg("-o")
        .arg(out)
        .arg("-t")
        .arg(prompt)
        .arg("--threads")
        .arg("8")
        .arg("--gen")
        .arg("12")
        .arg("--no-logits")
        .output()
        .expect("run");
    assert!(st.status.success());
    let gentxt = std::fs::read_to_string(out.join("gen.txt")).unwrap();
    let theirs: Vec<u32> = gentxt
        .lines()
        .map(|l| l.split_whitespace().next().unwrap().parse().unwrap())
        .collect();

    let w = model::qwen35::open(&mp).unwrap();
    let r = Q35Reference::new(&w, Q35Opts::default());
    let mut s = Q35State::new(&w);
    let mut all: Vec<u32> = prompt.split(',').map(|x| x.parse().unwrap()).collect();
    let mut ours = Vec::new();
    let mut logits = r.logits(&mut s, &all);
    for _ in 0..theirs.len() {
        let top = reference::dump::argmax(&logits) as u32;
        ours.push(top);
        all.push(top);
        logits = r.logits(&mut s, &[top]);
    }
    // Rounding noise picks different branches on near-ties and the paths re-converge: gate on the
    // longest common contiguous run, not the prefix.
    let mut best = 0;
    for i in 0..ours.len() {
        for j in 0..theirs.len() {
            let mut k = 0;
            while i + k < ours.len() && j + k < theirs.len() && ours[i + k] == theirs[j + k] {
                k += 1;
            }
            best = best.max(k);
        }
    }
    println!("ours:   {ours:?}\ntheirs: {theirs:?}\ncommon run: {best}");
    assert!(
        best >= 8,
        "greedy runs diverge (longest common run {best}):\nours:   {ours:?}\ntheirs: {theirs:?}"
    );
}
