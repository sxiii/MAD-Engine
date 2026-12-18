//! Needle retrieval at depth for qwen35moe (QM5): the needle.rs check rescaled to the 262144
//! context the model serves at (Q8_0 K/V, untiered cache — the F16 cache does not fit the card
//! there). Same method: a constant planted in llama.cpp source at a given depth, its digits asked
//! for and teacher-forced, thinking off. The cases reach to 240K tokens, three tenths short of the
//! served context; a needle that was not read gives digits at about −2.3 nats each.
//!
//! `AMD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_needle -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 262144;
/// Lowest sum of the log-probabilities of the digits after the first.
const FLOOR: f64 = -0.5;
/// The first digit must be among this many best tokens.
const FIRST_RANKS: usize = 8;
/// (prompt tokens, about; share of the haystack's lines in front of the needle; name; value)
const CASES: [(usize, f64, &str, &str); 3] = [
    (64_000, 0.1, "kFjordRetryBudget", "73906"),
    (128_000, 0.9, "kOchreRetryBudget", "26754"),
    (240_000, 0.5, "kHeronRetryBudget", "48213"),
];
/// Characters per token of `long250k.txt` (858,257 characters, 249,978 tokens).
const CHARS_PER_TOKEN: f64 = 858_257.0 / 249_978.0;

/// The user message: llama.cpp source cut at a line to about `size` tokens, the needle in it.
fn message(body: &str, size: usize, at: f64, name: &str, value: &str) -> String {
    assert!(!body.contains(value), "{value} occurs in the haystack");
    let budget = (size as f64 * CHARS_PER_TOKEN) as usize - 1600;
    let (mut kept, mut used) = (Vec::new(), 0);
    for line in body.split_inclusive('\n') {
        if used + line.len() > budget {
            break;
        }
        used += line.len();
        kept.push(line);
    }
    let row = (at * kept.len() as f64) as usize;
    format!(
        "Below are C++ source files from llama.cpp in one code block. Read the files, then answer the \
         question after the code block.\n\n```cpp\n{}static const int {name} = {value};\n{}```\n\n\
         Question: with what value is the constant `{name}` defined in the code above? Answer with the \
         number only.",
        kept[..row].concat(),
        kept[row..].concat()
    )
}

#[test]
#[ignore = "needs the GPU and AMD_ENGINE_QWEN36"]
fn needle_logprob() {
    let Ok(mp) = std::env::var("AMD_ENGINE_QWEN36") else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let text = std::fs::read_to_string(gguf::locate::prompt_path("long250k")).unwrap();
    let body = text.split_once("```cpp\n").unwrap().1;
    let body = &body[..body.rfind("```").unwrap()];

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let new_dec = || {
        let mut d = Decoder::with_tier(
            &g,
            &dw,
            CTX,
            w.cfg.rms_eps,
            w.cfg.rope_freq_base as f32,
            false,
            true,
            CTX,
        )
        .unwrap();
        d.prefill_alloc().unwrap();
        d
    };
    let mut dec = new_dec();
    let chunk = engine::decode::pf_max().max(1) as usize;
    // q35 has no PLE: prefill wants one zero slot per row, step exactly one
    let (zero, chunk_zero) = (vec![0f32; 2048], vec![0f32; chunk * 2048]);
    let greedy = SampleParams::greedy();
    let mut failed = Vec::new();
    // NEEDLE_ONLY = comma-separated case sizes, run in the order given (e.g. 128000,64000);
    // NEEDLE_FRESH = 1 builds a fresh decoder per case (bisects decoder-state carry-over)
    let only: Option<Vec<usize>> = std::env::var("NEEDLE_ONLY").ok().map(|v| {
        v.split(',')
            .map(|s| {
                s.trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("NEEDLE_ONLY = {v}"))
            })
            .collect()
    });
    let fresh = std::env::var("NEEDLE_FRESH").is_ok_and(|v| v == "1");
    let picked: Vec<(usize, f64, &str, &str)> = match &only {
        Some(o) => o
            .iter()
            .map(|&s| {
                CASES
                    .iter()
                    .copied()
                    .find(|c| c.0 == s)
                    .expect("NEEDLE_ONLY case")
            })
            .collect(),
        None => CASES.to_vec(),
    };
    for (size, at, name, value) in picked {
        if fresh {
            dec = new_dec();
        }
        let msg =
            serde_json::json!([{"role": "user", "content": message(body, size, at, name, value)}]);
        let prompt = tpl
            .render(
                &template::normalize_messages(&msg),
                None,
                Some(template::Effort::Off),
                true,
            )
            .unwrap();
        let mut ids = tok.encode(&prompt, true);
        let np = ids.len();
        let forced = tok.encode(value, false);
        ids.extend(&forced);
        assert!(ids.len() < CTX as usize, "{name}: {np} tokens");
        dec.reset().unwrap();
        let mut pos = 0usize;
        while pos < np - 1 {
            let n = (np - 1 - pos).min(chunk);
            eprintln!("  {name}: prefill {pos}..{}", pos + n);
            dec.prefill(
                &ids[pos..pos + n],
                pos as u32,
                &chunk_zero[..n * 2048],
                false,
            )
            .unwrap();
            pos += n;
        }
        let (mut first, mut sum, mut ranks) = (0.0f64, 0.0f64, Vec::new());
        for &want in &forced {
            dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
            let logits = dec.logits().unwrap();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
            let lp = logits[want as usize] as f64 - m - z.ln();
            if ranks.is_empty() {
                first = lp;
            } else {
                sum += lp;
            }
            ranks.push(
                logits
                    .iter()
                    .filter(|&&x| x > logits[want as usize])
                    .count(),
            );
            pos += 1;
        }
        println!(
            "{name} = {value} at {at} of {np} tokens: first digit {first:.3}, the others {sum:.4}, ranks {ranks:?}"
        );
        if sum < FLOOR || ranks[0] >= FIRST_RANKS || ranks[1..].iter().any(|&r| r != 0) {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "needles not read: {failed:?}");
}
