//! Dispatch tracing beside the recorder in `record.rs`, same line-budget precedent: the
//! MAD_KTRACE helpers live next to the code that emits them, moved, not rewritten.

// MAD_KTRACE=1: one line per dispatch (kernel, grid, push constants as u64 words) on stderr, with a
// CLOCK_MONOTONIC timestamp, so a gfxhub page fault can be pinned to the kernel that caused it by
// lining the last traced line up with `journalctl -k -o short-monotonic`. Host-side, printed before
// submission, so the culprit survives even a GPU reset.
#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

unsafe extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec);
}

fn kmono() -> f64 {
    const CLOCK_MONOTONIC: i32 = 1;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: C clock_gettime with a valid out pointer (x86_64 Linux).
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts.sec as f64 + ts.nsec as f64 * 1e-9
}

/// Debug environment flags, parsed once per process: `MAD_KTRACE=1` (dispatch trace),
/// `MAD_SYNC=1` (serialized per-dispatch submission), and the partial-sync bisection pair
/// `MAD_SYNC_K=N` (flush every N-th dispatch) / `MAD_SYNC_KN=name` (flush after every dispatch
/// whose kernel name contains `name`) — MAD_SYNC everywhere vs never, bisecting where a
/// concurrency-sensitive hang needs serialization.
pub(super) struct DebugFlags {
    pub(super) ktrace: bool,
    pub(super) sync: bool,
    pub(super) synck: usize,
    pub(super) synckn: String,
}

static DEBUG: std::sync::OnceLock<DebugFlags> = std::sync::OnceLock::new();

pub(super) fn debug() -> &'static DebugFlags {
    DEBUG.get_or_init(|| DebugFlags {
        ktrace: std::env::var("MAD_KTRACE").is_ok_and(|v| v == "1"),
        sync: std::env::var("MAD_SYNC").is_ok_and(|v| v == "1"),
        synck: std::env::var("MAD_SYNC_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        synckn: std::env::var("MAD_SYNC_KN").unwrap_or_default(),
    })
}

pub(super) fn trace_dispatch(name: &str, groups: [u32; 3], bytes: &[u8]) {
    if !debug().ktrace {
        return;
    }
    let t = kmono();
    let mut args = String::with_capacity(bytes.len() / 8 * 17);
    for c in bytes.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        use std::fmt::Write;
        let _ = write!(args, "{:016x} ", u64::from_le_bytes(w));
    }
    let line = format!(
        "ktrace t={t:.6} {name} g={}x{}x{} args={}",
        groups[0],
        groups[1],
        groups[2],
        args.trim_end()
    );
    eprintln!("{line}");
    // keep the tail for the fault report: the last dispatches submitted before a page fault are
    // the suspects, and re-finding them in a 3000-line log after a reset is painful
    push_recent(line);
}

/// MAD_KTRACE line for the untraced write commands (`copy`/`fill`): they can land anywhere in a
/// buffer, so a fault report without them misses whole classes of writers.
pub(super) fn trace_copy(detail: &str) {
    if !debug().ktrace {
        return;
    }
    push_recent(format!("ktrace t={:.6} {detail}", kmono()));
}

fn push_recent(line: String) {
    eprintln!("{line}");
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    recent.push_back(line);
    if recent.len() > 64 {
        recent.pop_front();
    }
}

static RECENT: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// The last 64 traced dispatches, oldest first (only populated with `MAD_KTRACE=1`).
pub fn recent_dispatches() -> Vec<String> {
    RECENT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .cloned()
        .collect()
}
