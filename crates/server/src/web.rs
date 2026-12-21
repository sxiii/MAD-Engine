//! The web stats dashboard (TODO WD1): `--web` serves this on its own port — the same data the
//! terminal control center ([`crate::hud`]) shows, with charts. The engine core is untouched: the
//! page polls `/api/stats`, which reads [`crate::hud::HudState`] (the engine thread's reports),
//! samples the amdgpu sysfs counters through the HUD's own reader, and keeps a history ring so the
//! charts have a timeline. Everything is plain data; no request ever reaches the GPU.
//!
//! The dashboard is a single embedded HTML file ([`PAGE`]) — no CDN, no build step, works offline.

use crate::hud::{self, HudState, Phase};
use crate::worker::GenStats;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const PAGE: &str = include_str!("web/dashboard.html");

/// The chat half of the dashboard (TODO WD2); split out for the file-length lint.
mod chat;

/// History samples kept per chart. The page polls at ~2 Hz, and a push is rate-limited to one per
/// [`PUSH_MIN`] — 1200 samples is ~10 minutes of timeline; older samples fall off the back.
const HIST: usize = 1200;
/// One history push at most per this long, whatever the poll rate (two tabs must not double it).
const PUSH_MIN: std::time::Duration = std::time::Duration::from_millis(400);
/// Per-request round times (ms) carried for the round-time chart, newest last.
const ROUND_HISTORY: usize = 240;

/// The dashboard's router: the page, its one JSON endpoint, and — when `--web` runs beside the
/// API — the chat half of WD2: `/api/v1/chat/completions`, the API's own chat handler behind the
/// dashboard's state, so the page talks to the engine on its own origin. `None` leaves the
/// dashboard stats-only (the router builds without an `App`).
pub fn router(state: Arc<Mutex<HudState>>, api: Option<Arc<crate::api::App>>) -> axum::Router {
    let shared = Arc::new(Shared {
        hud: state,
        gpu: Mutex::new(hud::GpuSysfs::discover()),
        hist: Mutex::new(Hist::default()),
        prev: Mutex::new(Prev::default()),
        started: Instant::now(),
        api,
        // The chat half's (WD2) admission queue, sized like the API's: the dashboard's questions
        // queue on their own permits — the engine worker serialises every client anyway.
        slots: Arc::new(tokio::sync::Semaphore::new(crate::api::MAX_PENDING)),
    });
    axum::Router::new()
        .route("/", axum::routing::get(index))
        .route("/api/stats", axum::routing::get(stats))
        .route("/api/v1/chat/completions", axum::routing::post(chat::chat))
        // A long conversation posts in one request; the API's limit is the dashboard's too.
        .layer(axum::extract::DefaultBodyLimit::max(
            crate::body::limit_bytes(),
        ))
        .with_state(shared)
}

async fn index() -> axum::response::Response {
    axum::response::Response::builder()
        .header("content-type", "text/html; charset=utf-8")
        .body(axum::body::Body::from(PAGE))
        .unwrap()
}

async fn stats(
    axum::extract::State(shared): axum::extract::State<Arc<Shared>>,
) -> axum::Json<Value> {
    axum::Json(shared.snapshot())
}

struct Shared {
    hud: Arc<Mutex<HudState>>,
    /// Discovered once at startup; `None` off an amdgpu card.
    gpu: Mutex<Option<hud::GpuSysfs>>,
    hist: Mutex<Hist>,
    prev: Mutex<Prev>,
    started: Instant,
    /// The API's app, for the chat half (WD2); `None` keeps the dashboard stats-only.
    api: Option<Arc<crate::api::App>>,
    /// The chat route's admission queue (sized like the API's).
    slots: Arc<tokio::sync::Semaphore>,
}

#[derive(Default)]
struct Hist {
    /// tokens/s produced since the previous sample (the decode-rate chart).
    rate: VecDeque<f64>,
    /// tokens/s of the running request alone.
    live: VecDeque<f64>,
    /// GPU busy %.
    busy: VecDeque<f64>,
    /// VRAM used GiB, and its fraction of the total.
    vram: VecDeque<f64>,
    vram_frac: VecDeque<f64>,
    /// Card power, W.
    power: VecDeque<f64>,
    /// Junction and edge temperature, °C.
    temp: VecDeque<f64>,
    edge: VecDeque<f64>,
    /// Fan rpm, and core clock MHz.
    fan: VecDeque<f64>,
    mhz: VecDeque<f64>,
    /// The context window's fill, 0..1.
    ctx: VecDeque<f64>,
    last_push: Option<Instant>,
}

#[derive(Default)]
struct Prev {
    at: Option<Instant>,
    predicted: u64,
    req: u64,
}

impl Shared {
    fn snapshot(&self) -> Value {
        let now = Instant::now();
        let sample = self
            .gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(hud::GpuSysfs::sample)
            .unwrap_or_default();
        let head = {
            let s = self.hud.lock().unwrap_or_else(|e| e.into_inner());
            Head {
                phase: s.phase,
                error: s.error.clone(),
                model_loaded: s.model_loaded,
                predicted_total: s.predicted_total,
                prompt_total: s.prompt_total,
                requests_done: s.requests_done,
                requests_failed: s.requests_failed,
                req_max: s.req_max,
                req_tokens: s.req_tokens,
                req_prompt: s.req_prompt,
                ctx: s.ctx,
                last: s.last_request.as_ref().map(gen_json),
                memory_report: s.memory_report.clone(),
                events: s.events.iter().take(50).cloned().collect(),
                config: s.config.clone(),
                model: s.model.clone(),
                vision: s.vision.clone(),
            }
        };
        // The rate of the moment: tokens produced per second since the previous poll.
        let (rate, live) = {
            let mut p = self.prev.lock().unwrap_or_else(|e| e.into_inner());
            let dt =
                p.at.map(|t| now.duration_since(t).as_secs_f64())
                    .unwrap_or(0.0);
            let r = if dt > 0.05 {
                ((head.predicted_total.saturating_sub(p.predicted)) as f64 / dt).round_to()
            } else {
                0.0
            };
            let l = if dt > 0.05 {
                ((head.req_tokens.saturating_sub(p.req)) as f64 / dt).round_to()
            } else {
                0.0
            };
            p.at = Some(now);
            p.predicted = head.predicted_total;
            p.req = head.req_tokens;
            (r, l)
        };
        let ctx_fill = if head.ctx > 0 {
            ((head.req_prompt + head.req_tokens) as f64 / head.ctx as f64).min(1.0)
        } else {
            0.0
        };
        let gpu_json = json!({
            "name": self.gpu.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|g| g.name.clone()),
            "busy": sample.busy,
            "vram": sample.vram,
            "power": sample.power,
            "temps": sample.temps,
            "fan": sample.fan,
            "mhz": sample.mhz,
        });
        // One history push per PUSH_MIN, whatever the poll rate: two open tabs share one timeline.
        {
            let mut h = self.hist.lock().unwrap_or_else(|e| e.into_inner());
            let due = h
                .last_push
                .is_none_or(|t| now.duration_since(t) >= PUSH_MIN);
            if due {
                h.last_push = Some(now);
                h.rate.push_back(rate);
                h.live.push_back(live);
                h.busy
                    .push_back(sample.busy.map(|b| b as f64).unwrap_or(f64::NAN));
                h.vram
                    .push_back(sample.vram.map(|(u, _)| u).unwrap_or(f64::NAN));
                h.vram_frac
                    .push_back(sample.vram.map(|(u, t)| u / t).unwrap_or(f64::NAN));
                h.power
                    .push_back(sample.power.map(|(w, _)| w).unwrap_or(f64::NAN));
                h.temp.push_back(
                    sample
                        .temps
                        .and_then(|(_, j)| j)
                        .map(|t| t as f64)
                        .unwrap_or(f64::NAN),
                );
                h.edge.push_back(
                    sample
                        .temps
                        .and_then(|(e, _)| e)
                        .map(|t| t as f64)
                        .unwrap_or(f64::NAN),
                );
                h.fan
                    .push_back(sample.fan.map(|f| f as f64).unwrap_or(f64::NAN));
                h.mhz
                    .push_back(sample.mhz.map(|m| m as f64).unwrap_or(f64::NAN));
                h.ctx.push_back(ctx_fill);
                // one DerefMut at a time: destructure the guard, then trim every ring
                let Hist {
                    rate,
                    live,
                    busy,
                    vram,
                    vram_frac,
                    power,
                    temp,
                    edge,
                    fan,
                    mhz,
                    ctx,
                    last_push: _,
                } = &mut *h;
                for q in [
                    rate, live, busy, vram, vram_frac, power, temp, edge, fan, mhz, ctx,
                ] {
                    while q.len() > HIST {
                        q.pop_front();
                    }
                }
            }
            let hist = json!({
                "rate": h.rate, "live": h.live, "busy": h.busy, "vram": h.vram,
                "vram_frac": h.vram_frac, "power": h.power, "temp": h.temp, "edge": h.edge,
                "fan": h.fan, "mhz": h.mhz, "ctx": h.ctx,
            });
            json!({
                "t": self.started.elapsed().as_secs_f64(),
                "phase": phase_str(head.phase),
                "error": head.error,
                "model_loaded": head.model_loaded,
                "model": head.model,
                "vision": head.vision,
                "config": head.config,
                "predicted_total": head.predicted_total,
                "prompt_total": head.prompt_total,
                "requests_done": head.requests_done,
                "requests_failed": head.requests_failed,
                "req": { "max": head.req_max, "tokens": head.req_tokens, "prompt": head.req_prompt },
                "ctx": head.ctx,
                "ctx_fill": ctx_fill,
                "rate": rate,
                "live_rate": live,
                "last": head.last,
                "memory_report": head.memory_report,
                "events": head.events,
                "gpu": gpu_json,
                "hist": hist,
            })
        }
    }
}

/// The state fields one snapshot reads (cloned out so the lock is held only for the copy).
struct Head {
    phase: Phase,
    error: Option<String>,
    model_loaded: bool,
    predicted_total: u64,
    prompt_total: u64,
    requests_done: u64,
    requests_failed: u64,
    req_max: u64,
    req_tokens: u64,
    req_prompt: u64,
    ctx: u64,
    last: Option<Value>,
    memory_report: Option<String>,
    events: Vec<String>,
    config: String,
    model: String,
    vision: String,
}

fn phase_str(p: Phase) -> &'static str {
    match p {
        Phase::Idle => "idle",
        Phase::Loading => "loading",
        Phase::Prefill => "prefill",
        Phase::Decode => "decode",
        Phase::Error => "error",
    }
}

/// The last request's report, narrowed to what the page charts (the full struct carries per-token
/// detail that belongs to `--round-log`, not the dashboard).
fn gen_json(g: &GenStats) -> Value {
    let prefill_tps = if g.prompt_s > 0.0 {
        g.prompt_n as f64 / g.prompt_s
    } else {
        0.0
    };
    let decode_tps = if g.predicted_s > 0.0 {
        g.predicted_n as f64 / g.predicted_s
    } else {
        0.0
    };
    let rounds = &g.round_ms;
    json!({
        "prompt_n": g.prompt_n,
        "cache_n": g.cache_n,
        "prefix_n": g.prefix_n,
        "predicted_n": g.predicted_n,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "draft_n": g.draft_n,
        "draft_accepted": g.draft_n_accepted,
        "eog": g.eog,
        "load_s": g.load_s,
        "queue_s": g.queue_s,
        "first_s": g.first_s,
        "total_s": g.total_s,
        "image_n": g.image_n,
        "parked": g.parked,
        "unparked": g.unparked,
        "round_ms": &rounds[rounds.len().saturating_sub(ROUND_HISTORY)..],
    })
}

trait Round {
    fn round_to(self) -> f64;
}
impl Round for f64 {
    fn round_to(self) -> f64 {
        (self * 10.0).round() / 10.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_starts_clean() {
        let r = router(Arc::new(Mutex::new(HudState::default())), None);
        let _ = r; // the router builds; the handlers need a runtime, exercised live in serve
        let h = Hist::default();
        assert!(h.rate.is_empty() && h.last_push.is_none());
    }

    #[test]
    fn phase_names_are_stable() {
        assert_eq!(phase_str(Phase::Idle), "idle");
        assert_eq!(phase_str(Phase::Decode), "decode");
    }
}
