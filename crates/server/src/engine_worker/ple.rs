//! Pin the host n-gram shard in the background so the worker can already
//! serve requests. On unload the worker joins the thread before unlocking.
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub(super) fn pin(
    w: Arc<model::Weights>,
    hud: Option<Arc<Mutex<crate::hud::HudState>>>,
) -> JoinHandle<bool> {
    thread::spawn(move || {
        let t = Instant::now();
        if w.ngram.owned {
            // MAD-FWSP: plegg table is already resident heap memory.
            eprintln!("engine: n-gram table is an owned plegg mirror, no mlock needed");
            return true;
        }
        if gpu::paged_ple() {
            return false;
        }
        let bytes = w.model.files[w.ple_table.t.shard].mmap.len() as u64;
        if gpu::available_ram().is_some_and(|free| free < bytes.saturating_add(1 << 30)) {
            eprintln!(
                "engine: n-gram table not locked (insufficient available RAM for the shard and 1 GiB reserve)"
            );
            return false;
        }
        let r = w.model.lock(&w.ple_table.t);
        let msg = match &r {
            Ok(()) => {
                let secs = t.elapsed().as_secs_f64();
                eprintln!("engine: n-gram table locked in RAM after {secs:.1} s");
                format!("n-gram table locked in RAM after {secs:.1} s")
            }
            Err(e) => {
                eprintln!(
                    "engine: n-gram table not locked ({e}); raise LimitMEMLOCK for this service"
                );
                format!("n-gram table not locked ({e})")
            }
        };
        crate::hud::update(&hud, |s| crate::hud::event(s, msg));
        r.is_ok()
    })
}