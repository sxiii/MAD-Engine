//! qwen35moe serving (QM4): the minimal GPU-worker path beside the qwen4exp one. No MTP, suffix
//! drafts, PLE, FWSP, shortlist, checkpoints or parking — the q35 file carries none of them. The
//! prompt goes through `prefill35` chunks (its last token through `step`, which runs the sampler
//! with the request's penalties), generation through plain steps into the API's [`Sink`]. One
//! request at a time; the model stays loaded until `Unload` frees the card and the next request
//! reloads it (there is no idle unload here).
//!
//! The KV format follows the 262144 budget measurement: F16 fits up to 131072, 262144 needs Q8_0
//! (the untiered cache of the 10 dense layers, `decode/build.rs` refuses a ring for q35).

use super::Options;
use crate::hud::{self, Phase};
use crate::worker::{Command, Failure, GenStats, Job, SessionTimes};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

fn internal(e: gpu::Error) -> Failure {
    super::failure(e)
}

/// Serves qwen35moe until every sender is gone. `eog` = the end-of-generation tokens.
pub fn run(
    rx: Receiver<Command>,
    model_path: PathBuf,
    eog: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    hud::update(&opt.hud, |s| s.phase = Phase::Loading);
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => return refuse(&rx, internal(e), &stopped),
    };
    // the dense `qwen35` (AREX-2, TODO AR2) opens its own view set; the worker needs only the
    // config and the model — the engine discriminates the path from the file's architecture
    let (cfg, model) = match model::gguf::Model::open(&model_path)
        .map_err(|e| Failure::Internal(e.to_string()))
        .and_then(|m| {
            let r = if m.kv_str("general.architecture").unwrap_or_default() == "qwen35" {
                model::qwen35::dense_from_gguf(m).map(|w| (w.cfg, w.model))
            } else {
                model::qwen35::from_gguf(m).map(|w| (w.cfg, w.model))
            };
            r.map_err(|e| Failure::Internal(e.to_string()))
        }) {
        Ok(x) => x,
        Err(e) => return refuse(&rx, e, &stopped),
    };
    // the PLE slot is 2048 floats a token on the moe path, 5120 on the dense one (stays zero)
    let ples_w = if cfg.n_embd == 5120 { 5120 } else { 2048 };
    let (dw, _) = match load(&g, &model, opt.reserve) {
        Ok(x) => x,
        Err(e) => {
            let f = match e {
                gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
                e => internal(e),
            };
            return refuse(&rx, f, &stopped);
        }
    };
    // untiered: q35's dense path reads the whole cache on the card (main.rs forces hot = ctx)
    let mut dec = match Decoder::with_tier(
        &g,
        &dw,
        opt.ctx,
        cfg.rms_eps,
        cfg.rope_freq_base as f32,
        false,
        opt.kv_q8,
        opt.ctx,
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(&g);
            return refuse(&rx, internal(e), &stopped);
        }
    };
    if let Err(e) = dec.prefill_alloc() {
        dw.free(&g);
        return refuse(&rx, internal(e), &stopped);
    }
    // the teacher MTP sidecar (TODO AR3): --mtp-sidecar turns --spec on for the dense file
    let mut sidecar = None;
    if let Some(p) = &opt.mtp_sidecar {
        let r = model::gguf::Model::open(p)
            .map_err(|e| Failure::Internal(format!("cannot open sidecar {p:?}: {e}")))
            .and_then(|m| {
                engine::weights::load_mtp_sidecar(&g, &m)
                    .map(|(sw, rep)| (m, sw, rep))
                    .map_err(internal)
            })
            .and_then(|(m, sw, rep)| {
                dec.set_mtp_sidecar(&sw)
                    .map_err(internal)
                    .map(|()| (m, sw, rep))
            });
        match r {
            Ok((m, sw, rep)) => {
                eprintln!(
                    "engine: MTP sidecar {} ({} tensors in {:.1} s)",
                    p.display(),
                    rep.tensors,
                    rep.upload_s
                );
                sidecar = Some((m, sw));
            }
            Err(f) => {
                dec.destroy();
                dw.free(&g);
                return refuse(&rx, f, &stopped);
            }
        }
    }
    loaded.store(true, Ordering::Release);
    eprintln!("engine: q35 loaded");
    hud::update(&opt.hud, |s| {
        s.phase = Phase::Idle;
        s.model = model_path.display().to_string();
    });
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Gen(job) => {
                let queue_s = job.queued.elapsed().as_secs_f64();
                if job.cancel.load(Ordering::Relaxed) {
                    job.sink.finish(Ok(GenStats::default()));
                    continue;
                }
                let result = generate(&mut dec, job, &eog, &opt, queue_s, 0.0, ples_w);
                match result {
                    Ok(()) => hud::update(&opt.hud, |s| s.phase = Phase::Idle),
                    Err(f) => {
                        eprintln!("engine: q35 generation failed: {f:?}");
                        hud::update(&opt.hud, |s| {
                            s.phase = Phase::Error;
                            s.requests_failed += 1;
                        });
                        if let Failure::Internal(_) = f {
                            stopped.store(true, Ordering::Release);
                        }
                    }
                }
            }
            Command::Unload { done, .. } => {
                dec.destroy();
                if let Some((_, sw)) = sidecar.take() {
                    sw.free(&g);
                }
                dw.free(&g);
                loaded.store(false, Ordering::Release);
                let _ = done.send(());
                break;
            }
            Command::ReloadPle { done, .. } => {
                let _ = done.send(Err("q35 carries no PLE table".into()));
            }
        }
    }
    loaded.store(false, Ordering::Release);
}

/// Every later request gets `f`: the card never came up, and the workload must not repeat.
fn refuse(rx: &Receiver<Command>, f: Failure, stopped: &AtomicBool) {
    stopped.store(true, Ordering::Release);
    eprintln!("engine: {f:?}");
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Gen(job) => job.sink.finish(Err(f.clone())),
            Command::Unload { done, .. } => {
                let _ = done.send(());
            }
            Command::ReloadPle { done, .. } => {
                let _ = done.send(Err("no model loaded".into()));
            }
        }
    }
}

/// One request end to end; finishes its sink. `Ok(())` = the sink got an answer, `Err` = a GPU
/// failure the sink was told about too (the caller only reports it).
#[allow(clippy::too_many_arguments)]
fn generate(
    dec: &mut Decoder<'_>,
    job: Job,
    eog: &[u32],
    opt: &Options,
    queue_s: f64,
    load_s: f64,
    ples_w: usize,
) -> Result<(), Failure> {
    let Job {
        req,
        sink,
        cancel,
        queued: _,
    } = job;
    match serve_req(dec, &req, sink, &cancel, eog, opt, queue_s, load_s, ples_w) {
        Ok(()) => Ok(()),
        Err(e) => {
            let m = e.to_string();
            let f = internal(e);
            eprintln!("engine: q35 request failed: {m}");
            Err(f)
        }
    }
}

/// Finishes the sink on every path; `Err` = a GPU failure (the caller reports it).
#[allow(clippy::too_many_arguments)]
fn serve_req(
    dec: &mut Decoder<'_>,
    req: &crate::worker::GenRequest,
    mut sink: Box<dyn crate::worker::Sink>,
    cancel: &Arc<AtomicBool>,
    eog: &[u32],
    opt: &Options,
    queue_s: f64,
    load_s: f64,
    ples_w: usize,
) -> Result<(), gpu::Error> {
    if !req.images.is_empty() {
        sink.finish(Err(Failure::Unavailable(
            "the q35 path runs without a vision tower".into(),
        )));
        return Ok(());
    }
    let n = req.prompt.len();
    if n == 0 {
        sink.finish(Err(Failure::Unavailable("empty prompt".into())));
        return Ok(());
    }
    // TODO AR3: the sidecar's drafts run the spec loop beside the plain one
    if opt.depth.drafts() > 0 && dec.mtp_sidecar() {
        return super::run35spec::serve(dec, req, sink, cancel, eog, opt, queue_s, load_s, ples_w)
            .map_err(|f| gpu::Error::Missing(format!("{f:?}")));
    }
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u32)
    });
    dec.reset()?;
    let zero = vec![0f32; 2048]; // q35 has no PLE; the slot stays zero
    let chunk = engine::decode::pf_max().max(1) as usize;
    let ples = vec![0f32; chunk * ples_w];
    let t_start = Instant::now();
    for c in (0..n - 1).step_by(chunk) {
        let hi = (c + chunk).min(n - 1);
        dec.prefill(
            &req.prompt[c..hi],
            c as u32,
            &ples[..(hi - c) * ples_w],
            false,
        )?;
    }
    let prompt_s = t_start.elapsed().as_secs_f64();
    hud::update(&opt.hud, |s| {
        s.phase = Phase::Decode;
        s.req_max = req.max_tokens as u64;
        s.req_tokens = 0;
        s.req_prompt = n as u64;
    });
    let mut rng = Mt19937::new(seed);
    let last_n = (req.sampling.last_n as usize).min(engine::sample::MAX_HIST);
    let mut generated: Vec<u32> = Vec::new();
    let mut round_ms: Vec<f32> = Vec::new();
    let mut eog_hit = false;
    while generated.len() < req.max_tokens {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let pos = n - 1 + generated.len();
        let mut p = SampleParams {
            temp: req.sampling.temp,
            top_k: req.sampling.top_k,
            top_p: req.sampling.top_p,
            min_p: req.sampling.min_p,
            repeat: req.sampling.repeat,
            freq: req.sampling.freq,
            present: req.sampling.present,
            n_hist: last_n as u32,
            ..SampleParams::bench()
        };
        p.rnd = rng.uniform();
        if p.penalties_on() {
            // the penalty history: the last `n_hist` tokens of prompt + generated (llama.cpp)
            let toks: Vec<u32> = req.prompt[..=pos]
                .iter()
                .chain(generated.iter())
                .copied()
                .collect();
            let from = toks.len().saturating_sub(last_n);
            for (h, &t) in p.hist.iter_mut().zip(&toks[from..]) {
                *h = t;
            }
            p.n_hist = (toks.len() - from) as u32;
        }
        let tok = if generated.is_empty() {
            req.prompt[n - 1]
        } else {
            generated[generated.len() - 1]
        };
        let tw = Instant::now();
        let (o, _) = dec.step(tok, pos as u32, &zero, &p)?;
        round_ms.push(tw.elapsed().as_secs_f64() as f32 * 1e3);
        generated.push(o.token);
        hud::update(&opt.hud, |s| {
            s.req_tokens += 1;
            s.predicted_total += 1;
        });
        if !sink.tokens(&[o.token]) {
            break; // the client is gone
        }
        if eog.contains(&o.token) {
            eog_hit = true;
            break;
        }
    }
    let total_s = t_start.elapsed().as_secs_f64();
    let predicted = generated.len();
    sink.finish(Ok(GenStats {
        prompt_n: n,
        prompt_s,
        predicted_n: predicted,
        // GenStats.predicted_s is the TOTAL generation seconds (as `gen_stats` reports
        // `s.gen_s`); dividing by the token count here made the API report ~27000 tok/s.
        predicted_s: (total_s - prompt_s).max(0.0),
        eog: eog_hit,
        first_s: prompt_s,
        total_s,
        round_ms,
        queue_s,
        load_s,
        session: SessionTimes {
            resume: "reset",
            ..Default::default()
        },
        ..Default::default()
    }));
    Ok(())
}
