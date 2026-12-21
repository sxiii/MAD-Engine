//! The speculative serving loop of the `qwen35` dense path (TODO AR3): the teacher MTP sidecar's
//! greedy drafts ([`engine::decode::Decoder::draft`]) verified by the chain verify window
//! ([`engine::decode::Decoder::window`]), with the generic accept rule of [`engine::spec::verdict`]
//! and the draw hand-back of [`engine::spec::column_draws`] / [`engine::spec::commit_draws`], so a
//! greedy request produces exactly the tokens plain decoding would. One request at a time, like the
//! plain loop beside it.

use super::Options;
use crate::hud::{self, Phase};
use crate::worker::{Failure, GenRequest, GenStats, SessionTimes};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::spec::{column_draws, commit_draws, verdict};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// One request end to end over the sidecar drafts; finishes its sink.
#[allow(clippy::too_many_arguments)]
pub(super) fn serve(
    dec: &mut Decoder<'_>,
    req: &GenRequest,
    sink: Box<dyn crate::worker::Sink>,
    cancel: &Arc<AtomicBool>,
    eog: &[u32],
    opt: &Options,
    queue_s: f64,
    load_s: f64,
    ples_w: usize,
) -> Result<(), Failure> {
    match serve_req(dec, req, sink, cancel, eog, opt, queue_s, load_s, ples_w) {
        Ok(()) => Ok(()),
        Err(e) => {
            let m = e.to_string();
            eprintln!("engine: q35 spec request failed: {m}");
            Err(super::failure(e))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_req(
    dec: &mut Decoder<'_>,
    req: &GenRequest,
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
    let depth = opt.depth.drafts().clamp(1, engine::decode::MAX_DRAFT);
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
    // the prompt but the last token, with the sidecar's cache cells filled per chunk
    for c in (0..n - 1).step_by(chunk) {
        let hi = (c + chunk).min(n - 1);
        dec.prefill(
            &req.prompt[c..hi],
            c as u32,
            &ples[..(hi - c) * ples_w],
            true,
        )?;
    }
    // the cell of the last prompt token, then the plain step that produces the first token
    let last_n = (req.sampling.last_n as usize).min(engine::sample::MAX_HIST);
    let mut rng = Mt19937::new(seed);
    let params = |rng: &mut Mt19937| {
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
        p
    };
    dec.draft(req.prompt[n - 1], (n - 1) as u32, 0)?;
    let mut p = params(&mut rng);
    fill_hist(&mut p, &req.prompt, &[], n - 1, last_n);
    let (o, _) = dec.step(req.prompt[n - 1], (n - 1) as u32, &zero, &p)?;
    let prompt_s = t_start.elapsed().as_secs_f64();
    hud::update(&opt.hud, |s| {
        s.phase = Phase::Decode;
        s.req_max = req.max_tokens as u64;
        s.req_tokens = 0;
        s.req_prompt = n as u64;
    });
    let mut generated: Vec<u32> = vec![o.token];
    if !sink.tokens(&[o.token]) {
        return Ok(());
    }
    let mut eog_hit = eog.contains(&o.token);
    let mut round_ms: Vec<f32> = Vec::new();
    let (mut draft_n, mut draft_acc) = (0usize, 0usize);
    // the spec rounds: draft the tokens after `tok`, verify [tok, d1..] as one window
    let mut tok = o.token;
    let mut pos = n; // the position `tok` stands at
    while !eog_hit && generated.len() < req.max_tokens {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let tw = Instant::now();
        let (drafts, _) = dec.draft(tok, pos as u32, depth)?;
        let ids: Vec<u32> = drafts.iter().map(|d| d.token).collect();
        let mut toks = vec![tok];
        toks.extend_from_slice(&ids);
        let cols = toks.len();
        let draws = column_draws(Some(&rng), cols);
        let mut ps: Vec<SampleParams> = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut p = params(&mut rng);
            p.rnd = draws[c];
            fill_hist(&mut p, &req.prompt, &generated, pos + c, last_n);
            ps.push(p);
        }
        let (outs, _) = dec.window(&toks, pos as u32, &[], &ps)?;
        round_ms.push(tw.elapsed().as_secs_f64() as f32 * 1e3);
        let samples: Vec<u32> = outs.iter().map(|s| s.token).collect();
        let hits: Vec<u32> = samples
            .iter()
            .filter(|t| eog.contains(t))
            .copied()
            .collect();
        let v = verdict(&ids, &samples, &hits);
        dec.accept(v.taken.len() as u32);
        commit_draws(Some(&mut rng), v.taken.len());
        draft_n += depth;
        draft_acc += v.taken.len() - 1;
        eog_hit = v.eog;
        let start = generated.len();
        for tk in &v.taken {
            if generated.len() >= req.max_tokens {
                break;
            }
            generated.push(*tk);
            hud::update(&opt.hud, |s| {
                s.req_tokens += 1;
                s.predicted_total += 1;
            });
        }
        if !generated[start..].is_empty() && !sink.tokens(&generated[start..]) {
            break; // the client is gone
        }
        if eog_hit || generated.len() >= req.max_tokens {
            break;
        }
        tok = *v.taken.last().unwrap();
        pos += v.taken.len();
    }
    let total_s = t_start.elapsed().as_secs_f64();
    let predicted = generated.len();
    sink.finish(Ok(GenStats {
        prompt_n: n,
        prompt_s,
        predicted_n: predicted,
        // GenStats.predicted_s is the TOTAL generation seconds (as `gen_stats` reports
        // `s.gen_s`); dividing by the token count here made the API report ~30000 tok/s.
        predicted_s: (total_s - prompt_s).max(0.0),
        draft_n,
        draft_n_accepted: draft_acc,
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

/// The penalty history of a token at `pos`: the last `last_n` tokens of prompt + generated.
fn fill_hist(p: &mut SampleParams, prompt: &[u32], generated: &[u32], pos: usize, last_n: usize) {
    if !p.penalties_on() {
        return;
    }
    let toks: Vec<u32> = prompt[..=pos.min(prompt.len() - 1)]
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
