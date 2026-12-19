//! QM2 diagnostic: per-layer max |ours − llama.cpp| for the `qwen35moe` reference.
//! Not a gate — prints where the divergence starts. Needs the model + tensor-dump-rdna3.
use reference::dump;
use reference::qwen35::{Q35Opts, Q35Reference, Q35State};
use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn where_it_diverges() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let mp = PathBuf::from(mp);
    let tool =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump-rdna3");
    if !tool.exists() {
        return eprintln!("tool absent, skipped");
    }
    let ids = "148489,26125,7921,11";
    let out = Path::new("/tmp/td-q35-diag");
    let _ = std::fs::remove_dir_all(out);
    let st = Command::new(&tool)
        .arg("-m")
        .arg(&mp)
        .arg("-o")
        .arg(out)
        .arg("-t")
        .arg(ids)
        .arg("--threads")
        .arg("8")
        .arg("-f")
        .arg("linear_attn_out-[0-9]|ffn_out")
        .output()
        .expect("run");
    assert!(st.status.success());
    let w = model::qwen35::open(&mp).unwrap();
    let r = Q35Reference::new(&w, Q35Opts::default());
    let mut s = Q35State::new(&w);
    let toks: Vec<u32> = ids.split(',').map(|x| x.parse().unwrap()).collect();
    let mut trace = Vec::new();
    r.logits_traced(&mut s, &toks, Some(&mut trace));
    let n = toks.len();
    let c0 = out.join("c0");
    println!("layer  type            max_abs   rel");
    for (i, l) in w.layers.iter().enumerate() {
        let gdn = matches!(l.mixer, model::qwen35::Q35Mixer::Gdn(_));
        for (slot, name) in [
            (
                2 * i,
                if gdn {
                    format!("linear_attn_out-{i}")
                } else {
                    format!("attn_output-{i}")
                },
            ),
            (2 * i + 1, format!("ffn_out-{i}")),
        ] {
            let path = c0.join(format!("{name}#0.bin"));
            if !path.exists() {
                continue; // attn layers' wo may be named differently; checked via ffn
            }
            let t = dump::read(&path).unwrap();
            let ours = &trace[slot];
            let mut max = 0f64;
            let mut refmax = 0f64;
            for k in 0..n {
                let o = &ours[k * 2048..(k + 1) * 2048];
                let r2 = &t.f[k * 2048..(k + 1) * 2048];
                for (a, b) in o.iter().zip(r2) {
                    max = max.max((a - b).abs() as f64);
                    refmax = refmax.max(b.abs() as f64);
                }
            }
            if max > 1e-3 {
                println!("{i:5}  {name:16} {max:.3e}  {:.3e}", max / refmax.max(1e-9));
            }
        }
    }
}
