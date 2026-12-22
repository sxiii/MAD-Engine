//! The per-round log of the engine thread (TODO B6).

use engine::spec;
use std::path::Path;

/// The log file of [`Options::round_log`], appended to; `None` (reported, not fatal) if it cannot be
/// opened.
pub fn open(p: &Path) -> Option<std::io::BufWriter<std::fs::File>> {
    append(p, 0o666)
        .map_err(|e| eprintln!("engine: round log {}: {e}", p.display()))
        .ok()
        .map(std::io::BufWriter::new)
}

/// Opens an existing log or creates it with `mode`, less the umask.
fn append(p: &Path, mode: u32) -> std::io::Result<std::fs::File> {
    use std::{
        fs::File,
        io::{ErrorKind, Read},
    };
    if p.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut options = File::options();
    options.append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, mode);
    #[cfg(not(unix))]
    let _ = mode;
    match options.clone().create_new(true).open(p) {
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
        other => return other,
    }
    // A projector, table or selected shard can be renamed or aliased.
    // Validate the existing file read-only before requesting write access.
    #[cfg(target_os = "linux")]
    let mut file = artifact::open(p)?;
    #[cfg(not(target_os = "linux"))]
    let mut file = File::open(p)?;
    let mut header = [0; 4];
    if !file.metadata()?.is_file()
        || (file.metadata()?.len() >= 4 && {
            file.read_exact(&mut header)?;
            &header == b"GGUF"
        })
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        options.open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }
    #[cfg(not(target_os = "linux"))]
    options.open(p)
}

/// `--test-token-log`. An option and not a variable, so that no server inherits it from a test.
pub fn token_log(
    path: Option<String>,
    opt: &crate::engine_worker::Options,
) -> Result<Option<std::path::PathBuf>, String> {
    if path.is_some() {
        if opt.round_log.is_none() {
            return Err("--test-token-log needs --round-log".into());
        }
        eprintln!("mad-engine-server: --test-token-log keeps the content of every answer on disk");
    }
    Ok(path.map(Into::into))
}

/// Parity runs only. Reversible token IDs never go to a normal round log.
pub fn write_tokens(
    path: &Path,
    prompt_n: usize,
    seed: u32,
    ids: &[u32],
    trace: Option<serde_json::Value>,
) {
    let mut row = serde_json::json!({"seed": seed, "prompt_n": prompt_n, "ids": ids});
    if let Some(t) = trace {
        row["schedule"] = t;
    }
    let result = append(path, 0o600)
        .and_then(|mut file| std::io::Write::write_fmt(&mut file, format_args!("{row}\n")));
    if let Err(e) = result {
        eprintln!("engine: test token log: {e}");
    }
}

/// The expert-heat profile of [`Options::expert_heat`], written at shutdown: every layer's 256
/// experts with their pick counts, most picked first, and the sampled windows behind them. The
/// profile is a picture of the routing over the whole run — what an expert cache or the choice of
/// `--host-expert-layers` would want to know. Errors are reported, not fatal.
pub fn write_heat(p: &Path, h: &engine::decode::Heat) {
    let layers: Vec<Vec<[u64; 2]>> = (0..h.counts.len())
        .map(|il| h.rank(il).into_iter().map(|(e, n)| [e as u64, n]).collect())
        .collect();
    let json = serde_json::json!({ "windows": h.windows, "layers": layers });
    match serde_json::to_vec(&json) {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(p, bytes) {
                eprintln!("engine: expert heat {}: {e}", p.display());
            }
        }
        Err(e) => eprintln!("engine: expert heat: {e}"),
    }
}

/// The per-window expert samples of [`Options::expert_windows`] (TODO O2 companion), appended at
/// the end of every request that sampled one: one JSON line per window the expert log recorded —
/// its position, columns, taken tokens, the distinct routed experts of every layer, and the wall
/// times of the window and the round. This is the per-window log O2's question needs (unique
/// experts per window per layer against the window's wait), serialized from the samples
/// [`spec::Stats::experts`] already carries; it changes no generation.
pub fn write_experts(p: &Path, prompt_n: usize, seed: u32, g: &spec::Generated) {
    if g.stats.experts.is_empty() {
        return;
    }
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    // wall seconds -> milliseconds, rounded to microseconds
    let ms = |x: f32| (x as f64 * 1e6).round() / 1e3;
    let mut f = match append(p, 0o600) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("engine: expert windows {}: {e}", p.display());
            return;
        }
    };
    use std::io::Write;
    let mut r = Ok(());
    for e in &g.stats.experts {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt_n, "seed": seed,
            "pos": e.pos, "cols": e.cols, "taken": e.taken,
            "distinct": e.distinct.iter().map(|&d| d as u32).collect::<Vec<_>>(),
            "trunk_ms": ms(e.trunk_s), "round_ms": ms(e.round_s),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: expert windows: {e}");
    }
}

/// One JSON line per round of `g`: request time (Unix seconds), prompt length, seed, then the
/// fields of [`spec::RoundLog`]. Write errors are reported once per request and otherwise ignored.
pub fn write_rounds(f: &mut impl std::io::Write, prompt: &[u32], seed: u32, g: &spec::Generated) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let r3 = |x: f32| (x as f64 * 1e3).round() / 1e3;
    let mut r = Ok(());
    for l in &g.stats.log {
        let line = serde_json::json!({
            "t": (t * 1e3).round() / 1e3, "prompt_n": prompt.len(), "seed": seed,
            "pos": l.pos, "source": l.source.as_str(),
            "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
            "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
            "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "short_miss": l.short_miss, "alt1": l.alt1, "rej1": l.rej1,
            "alt2": l.alt2, "rej2": l.rej2, "tree": l.tree,
            "draft_ms": r3(l.draft_ms), "verify_ms": r3(l.verify_ms), "round_ms": r3(l.round_ms),
        });
        r = r.and_then(|_| writeln!(f, "{line}"));
    }
    if let Err(e) = r.and_then(|_| f.flush()) {
        eprintln!("engine: round log: {e}");
    }
}

#[test]
fn round_log_refuses_weights_even_under_an_alias() {
    use std::{fs, io::Write};
    let root = std::env::temp_dir().join(format!("round-test-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let model = root.join("first.gguf");
    let alias = root.join("data");
    let log = root.join("rounds");
    fs::write(&model, b"GGUF fixture").unwrap();
    fs::hard_link(&model, &alias).unwrap();
    assert!(open(&model).is_none());
    assert!(open(&alias).is_none());
    for _ in 0..2 {
        writeln!(open(&log).unwrap(), "{{}}").unwrap();
    }
    assert_eq!(fs::read(&log).unwrap(), b"{}\n{}\n");
    assert_eq!(fs::read(&model).unwrap(), b"GGUF fixture");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn expert_windows_append_one_line_per_sampled_window() {
    use std::fs;
    let path = std::env::temp_dir().join(format!("expert-windows-test-{}", std::process::id()));
    let _ = fs::remove_file(&path);
    let sample = |pos: u32, cols: u8| spec::ExpertRound {
        pos,
        cols,
        taken: cols,
        distinct: [3; engine::decode::N_LAYER],
        trunk_s: 0.0081,
        round_s: 0.0084,
    };
    let g = spec::Generated {
        tokens: vec![],
        eog: false,
        stats: spec::Stats {
            experts: vec![sample(7, 3), sample(10, 2)],
            ..Default::default()
        },
        drafts: vec![],
        first_logits: None,
        cancelled: false,
    };
    write_experts(&path, 128, 1, &g);
    // a request without samples writes nothing (and does not create the file)
    let empty = spec::Generated {
        tokens: vec![],
        eog: false,
        stats: spec::Stats::default(),
        drafts: vec![],
        first_logits: None,
        cancelled: false,
    };
    write_experts(&path, 128, 2, &empty);
    let lines: Vec<serde_json::Value> = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["pos"], 7);
    assert_eq!(lines[0]["cols"], 3);
    assert_eq!(lines[0]["trunk_ms"], 8.1);
    assert_eq!(
        lines[0]["distinct"].as_array().unwrap().len(),
        engine::decode::N_LAYER
    );
    assert_eq!(lines[1]["pos"], 10);
    fs::remove_file(path).unwrap();
}

#[cfg(unix)]
#[test]
fn token_ids_need_the_option_and_stay_private() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let mut opt = crate::engine_worker::Options::serving();
    assert_eq!(token_log(None, &opt), Ok(None));
    assert!(token_log(Some("ids".into()), &opt).is_err());
    opt.round_log = Some("rounds".into());
    assert_eq!(token_log(Some("ids".into()), &opt), Ok(Some("ids".into())));
    let path = std::env::temp_dir().join(format!("token-test-{}", std::process::id()));
    write_tokens(&path, 3, 1, &[7, 8], None);
    write_tokens(&path, 3, 2, &[9], None);
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
    let mode = fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    fs::remove_file(path).unwrap();
}
