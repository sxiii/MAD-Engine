//! mad-engine developer CLI: what the model file says, without the GPU (`USAGE`).
#[macro_use]
extern crate stdio;

use std::io::{IsTerminal, Read};
mod companion;
mod storage;

const USAGE: &str = "\
MAD-Engine local inference and coding agent

  mad-engine                                             open this folder in the TUI and start or reuse the local engine
  mad-engine server [--help]                             run the local inference server only
  mad-engine bench-env                                     benchmark environment (optional)
  mad-engine bench-endpoint --help                         endpoint benchmark (optional)

  mad-engine --offline COMMAND                          same result: these commands use no network.
                                                          Before `agent` it limits the agent to status
  mad-engine agent --help                                isolated coding sessions
  mad-engine [--model FILE|DIR] [--ngram FILE] quant-check   check the model and host table
  mad-engine [--model FILE|DIR] [--ngram FILE] info          the model's configuration
  mad-engine [--model FILE|DIR] tokenize [--special] TEXT token ids of TEXT (TEXT - reads stdin)
  mad-engine [--model FILE|DIR] render < request.json     an OpenAI chat request as the rendered prompt
                                                          and its token ids
  mad-engine [--model FILE|DIR] storage|doctor|cache list [--json]
  mad-engine cache clean [--dry-run|--apply] [--json]     preview unless --apply
  mad-engine --help | --version

--model FILE|DIR  first shard or directory. Default: MAD_ENGINE_MODEL, else look for a compatible
                  pair in ./models/, the checkout's models/ or ~/.local/share/mad-engine/,
                  then the original name in ~/Downloads/
--ngram FILE      host table for info or quant-check (IQ4_NL, Q8_0, or BF16). Overrides MAD_ENGINE_NGRAM.
";

fn fail(msg: &str) -> ! {
    eprintln!("mad-engine: {msg}");
    std::process::exit(2)
}

/// The whole of stdin, read by `tokenize` (no TEXT) and `render`.
fn read_stdin() -> String {
    let mut s = String::new();
    std::io::stdin()
        .read_to_string(&mut s)
        .unwrap_or_else(|e| fail(&format!("read stdin: {e}")));
    s
}

/// The `info` lines both architectures share: layers and embd. `mtp` is `" + MTP"` or `""`.
fn print_config(c: &model::Config, mtp: &str) {
    if c.arch == model::Arch::MuseGlimmer {
        println!(
            "layers   {} trunk ({} local SWA, {} global){mtp}",
            c.n_layer,
            c.swa_pattern.iter().filter(|&&local| local).count(),
            c.swa_pattern.iter().filter(|&&local| !local).count(),
        );
        println!(
            "embd     {}  heads {}/{} x {}  ff {}  window {}",
            c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.ffn, c.sliding_window
        );
        return;
    }
    println!(
        "layers   {} trunk ({} GDN, {} attention){mtp}",
        c.n_layer,
        c.recurrent.iter().filter(|&&r| r).count(),
        c.recurrent.iter().filter(|&&r| !r).count(),
    );
    println!(
        "embd     {}  heads {}/{} x {}  experts {} top-{} ff {}",
        c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_expert, c.n_expert_used, c.expert_ff
    );
}

fn main() {
    companion::run();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        return agent::interactive().unwrap_or_else(|e| fail(&format!("{e:#}")));
    }
    let offline = args.first().is_some_and(|s| s == "--offline");
    if offline {
        args.remove(0);
    }
    if args.first().is_some_and(|x| x == "agent") {
        if offline {
            args.insert(2.min(args.len()), "--offline".into());
        }
        return agent::main(&args[1..]).unwrap_or_else(|e| fail(&format!("{e:#}")));
    }
    let mut model_arg = None;
    let mut ngram_arg = None;
    while matches!(
        args.first().map(String::as_str),
        Some("--model" | "--ngram")
    ) {
        let key = args.remove(0);
        let slot = if key == "--model" {
            &mut model_arg
        } else {
            &mut ngram_arg
        };
        if slot.is_some() {
            fail(&format!("duplicate {key}"));
        }
        if args.first().is_none_or(|v| v.starts_with("--")) {
            fail(&format!("{key} needs a value"));
        }
        *slot = Some(std::path::PathBuf::from(args.remove(0)));
    }
    match args.first().map(String::as_str) {
        Some("storage" | "doctor" | "cache") => {
            return storage::run(&args, model_arg, ngram_arg).unwrap_or_else(|e| fail(&e));
        }
        Some("info" | "tokenize" | "render" | "quant-check") => {}
        Some("--help" | "-h") => return println!("{}", USAGE.trim_end()),
        Some("--version") => return println!("mad-engine {}", env!("ENGINE_VERSION")),
        Some(other) => fail(&format!("unknown command {other:?}; --help lists them")),
        None => {
            eprintln!("{}", USAGE.trim_end());
            std::process::exit(2)
        }
    }
    let ngram = if matches!(args[0].as_str(), "info" | "quant-check") {
        if args.len() != 1 {
            fail("put --model and --ngram before the command");
        }
        model::ngram::resolve(ngram_arg).unwrap_or_else(|e| fail(&e.to_string()))
    } else {
        if ngram_arg.is_some() {
            fail("--ngram applies to info or quant-check");
        }
        None
    };
    let source = model::model_source(model_arg.is_some());
    let model_path = model::resolve_model(model_arg).unwrap_or_else(|e| {
        eprintln!("mad-engine: {e}");
        std::process::exit(1)
    });
    eprintln!("mad-engine: {} via {source}", model_path.display());
    // qwen35moe (TODO QM3): `model::Weights` cannot describe that architecture, but `info`
    // still reports its configuration from the GGUF header.
    if args[0] == "info"
        && let Ok(m) = model::gguf::Model::open(&model_path)
        && let Ok(c) = model::Config::from_gguf(&m)
        && c.arch != model::Arch::Qwen4Exp
    {
        println!("model    {}", model_path.display());
        println!("arch     {}", c.arch.prefix());
        println!("name     {}", m.kv_str("general.name").unwrap_or_default());
        println!("context  trained {}", c.context_train);
        print_config(&c, if c.has_mtp() { " + MTP" } else { "" });
        println!(
            "subs     hc:{} ple:{} indexer:{} mtp:{}",
            c.has_hc(),
            c.has_ple(),
            c.has_indexer(),
            c.has_mtp()
        );
        println!("tensors  {}  vocab {}", m.tensors().len(), c.vocab);
        std::process::exit(0);
    }
    // qwen35 (TODO AR2): tokenize/render read the raw GGUF — the tokenizer and the chat template
    // read it directly — and `model::Weights` describes the qwen4exp view set only (it refuses
    // every other architecture), so these commands never open the view set.
    if matches!(args[0].as_str(), "tokenize" | "render") {
        let model = model::gguf::Model::open(&model_path).unwrap_or_else(|e| fail(&e.to_string()));
        match args.first().map(String::as_str) {
            Some("tokenize") => {
                let special = args.iter().any(|a| a == "--special");
                let text = args
                    .iter()
                    .skip(1)
                    .find(|a| *a != "--special")
                    .cloned()
                    .unwrap_or_else(|| "-".into());
                let text = if text == "-" { read_stdin() } else { text };
                let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap_or_else(|e| fail(&e));
                println!("{:?}", tok.encode(&text, special));
            }
            _ => {
                let s = read_stdin();
                let req: serde_json::Value = serde_json::from_str(&s)
                    .unwrap_or_else(|e| fail(&format!("request JSON: {e}")));
                let effort = req
                    .get("reasoning_effort")
                    .and_then(|e| e.as_str())
                    .map(|e| template::Effort::parse(e).unwrap_or_else(|m| fail(&m)));
                let t = template::ChatTemplate::from_gguf(&model).unwrap_or_else(|e| fail(&e));
                let tools = req.get("tools").map(template::normalize_tools);
                let prompt = t
                    .render(
                        &template::normalize_messages(&req["messages"]),
                        tools.as_ref(),
                        effort,
                        true,
                    )
                    .unwrap_or_else(|e| fail(&format!("template error: {e}")));
                let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap_or_else(|e| fail(&e));
                let ids = tok.encode(&prompt, true);
                println!("{prompt}\n---\n{} tokens: {ids:?}", ids.len());
            }
        }
        return;
    }
    let weights = if args[0] == "quant-check" {
        let m = model::gguf::Model::open(&model_path).unwrap_or_else(|e| fail(&e.to_string()));
        let mut count = 0;
        for diff in m.tensors().iter().filter_map(model::verify::mismatch) {
            println!("{diff}");
            count += 1;
        }
        println!(
            "base model: {} tensors, {count} layout mismatches",
            m.tensors().len()
        );
        model::Weights::from_gguf(m, ngram.as_deref(), false)
    } else {
        model::Weights::open_with_ngram(&model_path, ngram.as_deref(), false)
    };
    let w = weights.unwrap_or_else(|e| {
        eprintln!("cannot open model: {e}");
        std::process::exit(1)
    });
    let model_path = model_path.display();
    match args.first().map(String::as_str) {
        Some("quant-check") => {
            println!("ngram    {}", w.ngram);
            println!("UD-IQ4_XS layout matches. Weight contents and inference were not tested.");
        }
        Some("info") => {
            let c = &w.cfg;
            println!("model    {model_path}");
            println!("profile  {}", w.layout.name());
            println!("ngram    {}", w.ngram);
            let census: Vec<String> = model::verify::census(&w.model)
                .iter()
                .map(|(ty, n)| format!("{n} {ty:?}"))
                .collect();
            println!("tensors  {}", census.join(", "));
            println!(
                "mtp      {}",
                model::verify::mtp_revision(&w.model, c.n_layer).name()
            );
            print_config(c, " + MTP");
            println!("tensors  {}  vocab {}", w.model.tensors().len(), c.vocab);
        }
        _ => unreachable!("tokenize/render and unknown commands are handled above"),
    }
}
