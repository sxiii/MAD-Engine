//! OpenAI-compatible inference server. See `--help` for options.
//!
//! `--spec 3` takes three margins. `--suffix K` verifies the continuation of a previous
//! match of K ≥ 3 tokens. The default `auto` requires eight tokens in answers and six in
//! tool calls, and skips thinking. `--no-suffix` uses only MTP. In tool calls, auto drafts
//! three tokens with margins 0.5, 1, 2. Use `--call-margins` to change them or
//! `--no-call-margins` to retain the request's depth.
//!
//! `--hud` / `--no-hud` (TODO U1): the control-center screen of the server's own terminal. It runs
//! by default when both stdin and stdout are a terminal; a piped route (llama-swap) never sees it.
//!
//! `--prefill` selects single f16 products (default), split operands (`split`), or
//! single f16 for dense products only (`dense`). `PF_F16` overrides the option.
//! `--round-log FILE` records draft sources, counts, margins and timings as JSONL.
//!
//! `--margins` takes three numbers with `--spec 3` (TODO S2). `--suffix K` (TODO C3): a round whose last
//! K ≥ 3 tokens occurred earlier in the sequence verifies the tokens that followed instead of MTP drafts;
//! `--suffix auto` (TODO C4, the default) by region: never in thinking, from 8 matched tokens in answer
//! text and 6 in tool calls.
//!
//! `--mmproj FILE` enables base64 images. Both resize targets default to 1024 tokens.
//! `--image-strict-max` enforces the upper limit. The vision tower streams any weights
//! that do not fit above `--vision-reserve MIB` (minimum 256 MiB) from host memory.
//!
//! Startup reads the tokenizer and template from the model. The first chat request
//! loads the weights after a VRAM budget check unless `--preload` was requested.

#[macro_use(eprintln)]
extern crate stdio;

use server::startup::{die, start_interruptible};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
fn main() {
    let shutdown = Arc::new(AtomicBool::new(false));
    let Some((addr, router, worker, hud_state, web_port, web_api)) =
        start_interruptible(std::env::args().skip(1).collect(), None, shutdown.clone())
    else {
        return;
    };
    // the control center's thread (TODO U1): `x` on its keyboard ends the server like Ctrl-C
    let (hud_shutdown_tx, mut hud_shutdown_rx) = tokio::sync::mpsc::channel(1);
    let hud_stop = Arc::new(AtomicBool::new(false));
    let mut hud_handle = None;
    if let Some(state) = hud_state.clone() {
        hud_handle = Some(server::hud::spawn(state, hud_shutdown_tx, hud_stop.clone()));
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
        if !listener.local_addr().is_ok_and(|a| a.ip().is_loopback()) {
            eprintln!("mad-engine-server: warning: non-loopback listener without authentication. Restrict access to trusted clients.");
        }
        eprintln!("mad-engine-server: listening on http://{addr}");
        let serve = axum::serve(listener, router);
        // The web stats dashboard (TODO WD1): its own listener beside the API's; the task dies
        // with the runtime below. The API port's warning applies to it the same way.
        if let (Some(port), Some(state)) = (web_port, hud_state.clone()) {
            let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or("127.0.0.1");
            let waddr = format!("{host}:{port}");
            let wrouter = server::web::router(state, Some(web_api));
            match tokio::net::TcpListener::bind(&waddr).await {
                Ok(wl) => {
                    eprintln!("mad-engine-server: web dashboard on http://{waddr}");
                    tokio::spawn(async move { axum::serve(wl, wrouter).await.unwrap() });
                }
                Err(e) => die(format!("cannot listen on {waddr}: {e}")),
            }
        }
        #[cfg(unix)]
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        #[cfg(unix)]
        let terminate = term.recv();
        #[cfg(windows)]
        let mut term = tokio::signal::windows::ctrl_break().unwrap();
        #[cfg(windows)]
        let terminate = term.recv();
        #[cfg(not(any(unix, windows)))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate => {}
            _ = hud_shutdown_rx.recv() => {}
        }
    });
    // Dropping the runtime drops every connection: running requests are cancelled, the job channel
    // closes, and the engine thread frees the card before the process ends.
    shutdown.store(true, Ordering::Release);
    drop(rt);
    worker.join().unwrap();
    // the HUD thread restores the terminal on its way out (TODO U1)
    hud_stop.store(true, Ordering::Relaxed);
    if let Some(h) = hud_handle {
        let _ = h.join();
    }
}
