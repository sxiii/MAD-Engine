//! qwen35 serving options (QM4, AR2): what the server forces and refuses before it starts the
//! minimal q35 worker (`engine_worker::run35`). The q35 file carries no MTP block, no PLE table
//! and no indexer, so every qwen4exp-only mechanism is off or refused here; the KV format follows
//! the 262144 budget measurement (`engine/tests/q35_budget.rs`): F16 fits up to 131072, 262144
//! needs Q8_0, and the cache is untiered at any context. Both `qwen35moe` and the dense `qwen35`
//! (AREX-2, TODO AR2) go through this dispatch — the worker opens the dense view set itself.

use crate::engine_worker::Options;
use std::sync::Arc;

/// The architecture dispatch of `main`: a qwen35moe file forces the q35 options and serves
/// without `model::Weights`; any other file opens the qwen4exp weights as before.
/// `(model path, header, q4 weights or None for q35, MTP revision)`.
type Opened = (
    String,
    model::gguf::Model,
    Option<Arc<model::Weights>>,
    Option<model::verify::MtpRevision>,
);

pub fn dispatch(
    model: Option<String>,
    ngram_table: Option<String>,
    mtp_q4k: bool,
    args: &[String],
    opt: &mut Options,
) -> Result<Opened, String> {
    // the table resolves before the model, as it always did
    model::ngram::resolve(ngram_table.clone().map(Into::into)).map_err(|e| e.to_string())?;
    // directory discovery as the q4 path always had it: a scanned pair beats a missing exact name
    let path = model::resolve_model(model.map(Into::into))?
        .display()
        .to_string();
    let head = model::gguf::Model::open(&path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let arch = head.kv_str("general.architecture").unwrap_or_default();
    if arch != "qwen35moe" && arch != "qwen35" {
        let (w, m) = crate::ngram::load(Some(path.clone()), ngram_table, mtp_q4k)?;
        return Ok((path, head, Some(w), Some(m)));
    }
    guard(args, opt, arch)?;
    Ok((path, head, None, None))
}

/// The worker thread: the qwen4exp loop for q4 weights, the minimal one for q35.
#[allow(clippy::too_many_arguments)]
pub fn spawn(
    w: Option<Arc<model::Weights>>,
    rx: std::sync::mpsc::Receiver<crate::worker::Command>,
    model_path: String,
    eog: Vec<u32>,
    special: Vec<u32>,
    opt: Options,
    loaded: Arc<std::sync::atomic::AtomicBool>,
    stopped: Arc<std::sync::atomic::AtomicBool>,
) {
    match w {
        Some(w) => crate::engine_worker::run(rx, w, eog, special, opt, loaded, stopped),
        None => crate::engine_worker::run35::run(rx, model_path.into(), eog, opt, loaded, stopped),
    }
}

/// `Err(reason)` = a flag the q35 path cannot serve. On `Ok` the options are forced for q35:
/// depth off, no suffix, no shortlist, untiered cache.
pub fn guard(args: &[String], opt: &mut Options, arch: &str) -> Result<(), String> {
    let has = |k: &str| args.iter().any(|x| x == k);
    if opt.seqs != 1 {
        return Err(format!("--seqs: {arch} serves one sequence"));
    }
    if opt.host_expert_layers != 0 {
        return Err(format!("--host-expert-layers: not wired for {arch}"));
    }
    if has("--lora") {
        return Err(format!("--lora: not wired for {arch}"));
    }
    if opt.vision.is_some() {
        return Err(format!(
            "--mmproj: the {arch} path runs without a vision tower"
        ));
    }
    if has("--fwsp") {
        return Err(format!("--fwsp: not wired for {arch}"));
    }
    if opt.ctx > 262144 {
        return Err(format!("--ctx: {arch} serves up to 262144"));
    }
    // the dense file's cache is 4 KV heads × 256 (a fraction of the moe's), so F16 fits any
    // context; only the moe's wide cache needs Q8_0 at 262144 (q35_budget.rs)
    if arch == "qwen35moe" && opt.ctx == 262144 && !opt.kv_q8 {
        return Err(
            "--ctx 262144 with qwen35moe needs --kv q8 (the F16 cache does not fit the card)"
                .into(),
        );
    }
    // TODO AR3: the dense file drafts through the teacher MTP sidecar (--mtp-sidecar); the moe
    // file carries no block of its own and stays plain
    let sidecar = opt.mtp_sidecar.is_some();
    if opt.depth.drafts() > 0 && !(arch == "qwen35" && sidecar) {
        eprintln!(
            "mad-engine-server: --spec forced off, {arch} carries no MTP block{}",
            if arch == "qwen35" {
                " (pass --mtp-sidecar FILE to draft)"
            } else {
                ""
            }
        );
    }
    if arch != "qwen35" || !sidecar {
        opt.depth = engine::spec::Depth::Off;
    }
    opt.tree = false; // the dense sidecar drafts chain windows only
    opt.suffix = None;
    opt.shortlist = 0;
    opt.hot = opt.ctx; // untiered: the dense path reads the whole cache on the card
    Ok(())
}
