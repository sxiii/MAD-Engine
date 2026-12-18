//! amd-engine developer CLI: what the model file says, without the GPU (`USAGE`).
use std::io::Read;

const USAGE: &str = "\
amd-engine: look at the model file (no GPU involved)

  amd-engine [--model FILE] [--ngram FILE] quant-check   check the model and host table
  amd-engine [--model FILE] [--ngram FILE] info          the model's configuration
  amd-engine [--model FILE] tokenize [--special] TEXT token ids of TEXT (TEXT - reads stdin)
  amd-engine [--model FILE] render < request.json     an OpenAI chat request as the rendered prompt
                                                          and its token ids
  amd-engine --help | --version

--model FILE      first shard of the model. Defaults to AMD_ENGINE_MODEL or the standard locations.
--ngram FILE      host table for info or quant-check (IQ4_NL or BF16). Overrides AMD_ENGINE_NGRAM.
";

fn fail(msg: &str) -> ! {
    eprintln!("amd-engine: {msg}");
    std::process::exit(2)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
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
        Some("info" | "tokenize" | "render" | "quant-check") => {}
        Some("--help" | "-h") => return print!("{USAGE}"),
        Some("--version") => return println!("amd-engine {}", env!("ENGINE_VERSION")),
        Some(other) => fail(&format!("unknown command {other:?}; --help lists them")),
        None => {
            eprint!("{USAGE}");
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
    let model_path = model_arg.unwrap_or_else(|| {
        model::gguf::locate::find_model().unwrap_or_else(|e| {
            eprintln!("amd-engine: {e}");
            std::process::exit(1)
        })
    });
    let cannot = |what: String| -> ! {
        eprintln!("cannot {what}");
        std::process::exit(1)
    };
    let open = |p: &std::path::Path| -> model::gguf::Model {
        model::gguf::Model::open(p).unwrap_or_else(|e| cannot(format!("open model: {e}")))
    };
    match args.first().map(String::as_str) {
        Some("quant-check") => {
            let m = open(&model_path);
            let mut count = 0;
            for diff in m.tensors().iter().filter_map(model::verify::mismatch) {
                println!("{diff}");
                count += 1;
            }
            println!(
                "base model: {} tensors, {count} layout mismatches",
                m.tensors().len()
            );
            let w = model::Weights::from_gguf(m, ngram.as_deref(), false)
                .unwrap_or_else(|e| cannot(format!("open model: {e}")));
            println!("ngram    {}", w.ngram);
            println!("UD-IQ4_XS layout matches. Weight contents and inference were not tested.");
        }
        Some("info") => {
            let m = open(&model_path);
            let c = model::Config::from_gguf(&m)
                .unwrap_or_else(|e| cannot(format!("read config: {e}")));
            if c.arch != model::Arch::Qwen4Exp {
                println!("model    {}", model_path.display());
                println!("arch     {}", c.arch.prefix());
                println!("name     {}", m.kv_str("general.name").unwrap_or_default());
                println!("context  trained {}", c.context_train);
                println!(
                    "layers   {} trunk ({} GDN, {} attention){}",
                    c.n_layer,
                    c.recurrent.iter().filter(|&&r| r).count(),
                    c.recurrent.iter().filter(|&&r| !r).count(),
                    if c.has_mtp() { " + MTP" } else { "" }
                );
                println!(
                    "embd     {}  heads {}/{} x {}  experts {} top-{} ff {}",
                    c.n_embd,
                    c.n_head,
                    c.n_head_kv,
                    c.head_dim,
                    c.n_expert,
                    c.n_expert_used,
                    c.expert_ff
                );
                println!(
                    "subs     hc:{} ple:{} indexer:{} mtp:{}",
                    c.has_hc(),
                    c.has_ple(),
                    c.has_indexer(),
                    c.has_mtp()
                );
                println!("tensors  {}  vocab {}", m.tensors().len(), c.vocab);
                return;
            }
            let w = model::Weights::from_gguf(m, ngram.as_deref(), false)
                .unwrap_or_else(|e| cannot(format!("open model: {e}")));
            let c = &w.cfg;
            println!("model    {}", model_path.display());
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
            println!(
                "layers   {} trunk ({} GDN, {} attention) + MTP",
                c.n_layer,
                c.recurrent.iter().filter(|&&r| r).count(),
                c.recurrent.iter().filter(|&&r| !r).count()
            );
            println!(
                "embd     {}  heads {}/{} x {}  experts {} top-{} ff {}",
                c.n_embd,
                c.n_head,
                c.n_head_kv,
                c.head_dim,
                c.n_expert,
                c.n_expert_used,
                c.expert_ff
            );
            println!("tensors  {}  vocab {}", w.model.tensors().len(), c.vocab);
        }
        Some("tokenize") => {
            let special = args.iter().any(|a| a == "--special");
            let text = args
                .iter()
                .skip(1)
                .find(|a| *a != "--special")
                .cloned()
                .unwrap_or_else(|| "-".into());
            let text = if text == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).unwrap();
                s
            } else {
                text
            };
            let m = open(&model_path);
            let tok = tokenizer::Tokenizer::from_gguf(&m).unwrap();
            println!("{:?}", tok.encode(&text, special));
        }
        Some("render") => {
            let m = open(&model_path);
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap();
            let req: serde_json::Value = serde_json::from_str(&s).expect("request JSON");
            let effort = req
                .get("reasoning_effort")
                .and_then(|e| e.as_str())
                .map(|e| {
                    template::Effort::parse(e).unwrap_or_else(|m| {
                        eprintln!("{m}");
                        std::process::exit(2)
                    })
                });
            let t = template::ChatTemplate::from_gguf(&m).unwrap();
            let tools = req.get("tools").map(template::normalize_tools);
            let prompt = t
                .render(
                    &template::normalize_messages(&req["messages"]),
                    tools.as_ref(),
                    effort,
                    true,
                )
                .unwrap_or_else(|e| {
                    eprintln!("template error: {e}");
                    std::process::exit(2)
                });
            let tok = tokenizer::Tokenizer::from_gguf(&m).unwrap();
            let ids = tok.encode(&prompt, true);
            println!("{prompt}\n---\n{} tokens: {ids:?}", ids.len());
        }
        _ => unreachable!("commands are checked above"),
    }
}
