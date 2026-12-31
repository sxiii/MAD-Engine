#[cfg(feature = "multi-gpu")]
mod multi;
mod options;
use options::Flags;
mod report;
use std::sync::atomic::Ordering;
mod settings;
use crate::{args, profile};

use crate::api::{App, router};
use crate::engine_worker;
use std::sync::{Arc, atomic::AtomicBool};

pub fn die(msg: String) -> ! {
    eprintln!("mad-engine-server: {msg}");
    std::process::exit(2)
}

/// Shared CLI bootstrap. As in the standalone server, invalid options
/// terminate the command. No listener is created here.
pub fn start(a: Vec<String>) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    start_native(a, None)
}

/// What `--web` asks for (TODO WD1): the port of the stats dashboard's own listener.
pub type Web = Option<u16>;

/// The optional directory comes from the leased local session, never a request.
pub fn start_native(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
) -> Option<(String, axum::Router, std::thread::JoinHandle<()>)> {
    let (addr, router, worker, _, _, _) = start_interruptible(a, checkpoint, Arc::default())?;
    Some((addr, router, worker))
}

fn serving(a: &[String]) -> bool {
    match args::check(a).unwrap_or_else(|e| die(e)) {
        args::Early::Help => {
            print!("{}", args::USAGE);
            return false;
        }
        args::Early::Version => {
            println!("mad-engine-server {}", env!("ENGINE_VERSION"));
            return false;
        }
        args::Early::ListDevices => {
            let all = gpu::devices().unwrap_or_else(|e| die(e.to_string()));
            all.iter().for_each(|d| println!("{d}"));
            return false;
        }
        args::Early::Serve => {}
    }

    true
}
type Worker = std::thread::JoinHandle<()>;
/// The HUD screen's state, when the process owns a terminal for it.
type Hud = Option<Arc<std::sync::Mutex<crate::hud::HudState>>>;

pub fn start_interruptible(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, axum::Router, Worker, Hud, Web, Arc<App>)> {
    let (addr, app, worker, hud, web) = start_app(a, checkpoint, shutdown)?;
    // The web dashboard's chat half (TODO WD2) rides this same app state on its own listener.
    Some((addr, router(app.clone()), worker, hud, web, app))
}

#[cfg(feature = "probe4")]
pub fn start_probe_lab(a: Vec<String>) -> Option<(Arc<App>, std::thread::JoinHandle<()>)> {
    let (_, mut app, worker, _) = start_app(a, None, Arc::default())?;
    if app.private_scores() {
        let config = &mut Arc::get_mut(&mut app)?.config;
        for cap in ["private_group", "raw_pair"] {
            config["capabilities"][cap] = serde_json::json!(true);
        }
    }
    Some((app, worker))
}

fn start_app(
    a: Vec<String>,
    checkpoint: Option<(std::path::PathBuf, std::fs::File)>,
    shutdown: Arc<AtomicBool>,
) -> Option<(String, Arc<App>, Worker, Hud, Web)> {
    if !serving(&a) || shutdown.load(Ordering::Acquire) {
        return None;
    }
    args::check_prefill_chunk().unwrap_or_else(|e| die(e));
    let flags = Flags(&a);
    let arg = |k: &str| flags.arg(k);
    let flag = |k: &str| flags.flag(k);
    let addr = flags.address();
    let mut opt = engine_worker::Options::serving();
    #[cfg(feature = "multi-gpu")]
    let split = multi::parse(&flags, checkpoint.is_some()).unwrap_or_else(|e| die(e));
    if let Some(d) = arg("--device") {
        gpu::select_device(&d);
    }
    let ctx_class = flags.cache(&mut opt);
    if opt.seqs > 2 && checkpoint.is_some() {
        die("--experimental-seqs cannot restore a native checkpoint".into());
    }
    engine_worker::placement::configure(&mut opt, arg, flag).unwrap_or_else(|e| die(e));
    let spec = flags.speculation(&mut opt);
    opt.shutdown = shutdown.clone();
    let resident = flags.resources(&mut opt);
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    let vision = flags.images(&mut opt);
    // Keep --print-plan's structured refusal. A lazy server must surface the
    // same configuration error before accepting its first HTTP request.
    if !flag("--print-plan") {
        engine::decode::Decoder::check_sweep_layout(
            opt.ctx,
            opt.hot,
            opt.kv_q8,
            opt.seqs,
            opt.vision.is_some(),
        )
        .unwrap_or_else(|e| die(e.to_string()));
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    // The web stats dashboard (TODO WD1): `--web` (or `--web-port`) serves the HUD's data source
    // with charts on its own port; the port defaults to the API port + 1.
    let web_port = if flag("--web") || arg("--web-port").is_some() {
        Some(match arg("--web-port") {
            Some(v) => v
                .parse::<u16>()
                .ok()
                .filter(|p| (1024..=65535).contains(p))
                .unwrap_or_else(|| die(format!("--web-port {v}: an integer 1024–65535"))),
            None => {
                let api: u32 = addr
                    .rsplit(':')
                    .next()
                    .unwrap_or("8090")
                    .parse()
                    .unwrap_or(8090);
                let web = api
                    .checked_add(1)
                    .unwrap_or_else(|| die("--web: the API port leaves no room for +1".into()));
                u16::try_from(web).unwrap_or_else(|_| {
                    die("--web: the API port + 1 overflows u16; use --web-port".into())
                })
            }
        })
    } else {
        None
    };
    // The control center (TODO U1): a redrawn screen in a terminal; a piped route never sees it.
    let hud_on = if flag("--no-hud") {
        false
    } else if flag("--hud") {
        true
    } else {
        use std::io::IsTerminal;
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
    };
    // The dashboard reads the same state, so `--web` alone still builds it (TODO WD1).
    let hud_state = (hud_on || web_port.is_some()).then(|| {
        let config = format!(
            "ctx {} · kv {} · spec {} · prefill {} · port {}",
            opt.ctx,
            if opt.kv_q8 { "q8" } else { "f16" },
            opt.depth.drafts(),
            engine::decode::prefill_format().name(),
            addr.rsplit(':').next().unwrap_or("?"),
        );
        Arc::new(std::sync::Mutex::new(crate::hud::HudState {
            config,
            ctx: opt.ctx as u64,
            ..Default::default()
        }))
    });
    opt.hud = hud_state.clone();
    // qwen35moe (TODO QM3) and qwen4exp in one dispatch: the guard sees the parsed options.
    let (model_path, head, w, mtp) = crate::q35::dispatch(
        arg("--model"),
        arg("--ngram"),
        flag("--mtp-q4k"),
        &a,
        &mut opt,
    )
    .unwrap_or_else(|e| die(e));
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app = App::new(&head, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    flags.tokenizer(&mut opt, &mut app, &spec);
    flags.sampling(&mut app);
    // the online depth cap: every margin policy of this run gains it together
    if flag("--spec-adaptive") {
        opt.depth = opt.depth.adaptive(true);
        if let Some(p) = opt.suffix.as_mut() {
            p.call_depth = p.call_depth.map(|d| d.adaptive(true));
        }
    }
    // MAD-FWSP (E5): --fwsp off|dry-run|apply + журнал + потолок строк
    if let Some(o) =
        crate::fwsp::Options::from_args(&arg).unwrap_or_else(|e| die(format!("--fwsp: {e}")))
    {
        eprintln!(
            "mad-engine-server: FWSP {} ({} → {}), max rows {}",
            o.mode.name(),
            o.plegg.display(),
            o.journal.display(),
            o.max_rows
        );
        if crate::fwsp::kill_switch_active() {
            eprintln!(
                "mad-engine-server: FWSP_AUTO_APPLY=0 — kill-switch активен (apply → dry-run)"
            );
        }
        app.fwsp = Some(o);
    }
    #[cfg(feature = "multi-gpu")]
    let split = split.map(|config| {
        let w = w
            .as_ref()
            .unwrap_or_else(|| die("--devices needs a loadable q4 model".into()))
            .clone();
        let mut cfg = config.resolve(&w, &opt).unwrap_or_else(|e| die(e));
        if let Some(speeds) = &cfg.speeds
            && (!flag("--print-config") || flag("--print-plan"))
        {
            cfg.plan.fit(&w, speeds).unwrap_or_else(|e| die(e));
        }
        cfg
    });
    let (n, shortlist) = (spec.n, spec.shortlist);
    app.vision = vision;
    // the control center shows the model it reports and whether the vision projector is on
    if let Some(state) = &hud_state {
        let vision_txt = app
            .vision
            .as_ref()
            .map(|_| "mmproj on".to_string())
            .unwrap_or_else(|| "off".into());
        crate::hud::update(&Some(state.clone()), |s| {
            s.model = app.model_id.clone();
            s.vision = vision_txt;
        });
    }
    let special = app.tok.special_ids();
    let mut config_w = None;
    if let Some(w) = &w {
        if flag("--disk-cache") {
            match engine_worker::disk::unsupported(&opt, checkpoint.is_some()) {
                Some(reason) => eprintln!("engine: disk cache: off, {reason}"),
                None => opt.disk_requested = true,
            }
        }
        #[cfg(feature = "multi-gpu")]
        if let Some(config) = &split
            && flag("--print-plan")
        {
            config.probe(w).unwrap_or_else(|e| die(e));
            return None;
        }
        if flag("--print-plan") {
            engine_worker::placement::print(w, &opt, &special, arg("--heap-snapshot"))
                .unwrap_or_else(|e| die(e));
            return None;
        }
        app.placement = opt.placement.report.clone();
        let effective = if opt.shortlist == 0 {
            0
        } else {
            engine::decode::Decoder::shortlist_static_len(
                &engine::spec::shortlist_ids(&special, opt.shortlist),
                engine::spec::SHORTLIST_RING,
            )
            .unwrap_or_else(|e| die(format!("--shortlist {shortlist} failed validation. {e}")))
        };
        if effective != opt.shortlist {
            eprintln!("mad-engine-server: --shortlist {shortlist} uses {effective} static tokens");
        }
        let persist = checkpoint.is_some() && engine_worker::snapshot::supported(&opt);
        let report = report::Resolved {
            n,
            ctx_class,
            resident,
            effective,
            mtp: mtp.unwrap_or(model::verify::MtpRevision::Unknown),
        };
        #[cfg(feature = "multi-gpu")]
        if let Some(config) = &split {
            app.config["parallel"] = config.describe();
            app.config["parallel"]["preview"] = serde_json::json!(flag("--print-config"));
        }
        if !report.configure(&flags, &addr, w, &opt, &mut app) {
            return None;
        }
        if shutdown.load(Ordering::Acquire) {
            return None;
        }
        if let Some((dir, lease)) = checkpoint {
            if persist {
                match engine_worker::snapshot::Snapshot::new(dir, lease, &app.config, w) {
                    Ok(snapshot) => opt.snapshot = Some(snapshot),
                    Err(e) => eprintln!("engine: cannot identify checkpoint build: {e}"),
                }
            }
            app.config["native_checkpoint"] = serde_json::json!(opt.snapshot.is_some());
        }
        config_w = Some(w.clone());
    } else {
        // q35 (moe or dense AREX-2): no placement, no shortlist, no MTP block; the config reports
        // what runs.
        let exe = std::env::current_exe().ok();
        let arch = head.kv_str("general.architecture").unwrap_or("qwen35moe");
        app.config = serde_json::json!({
            "profile": arch,
            "ngram": serde_json::Value::Null,
            "mtp_block": serde_json::Value::Null,
            "mtp_active": false,
            "mmproj": false,
            "reasoning_budget": app.reasoning_budget,
            "no_tools_note": app.no_tools_note,
            "stream_whole": app.stream_whole,
            "kv": if opt.kv_q8 { "q8_0" } else { "f16" },
            "seqs": opt.seqs,
            "host_expert_layers": 0,
            "ctx": ctx_class,
            "seq_ctx": opt.ctx,
            "kv_hot": opt.hot,
            "spec_depth": 0,
            "spec_adaptive": opt.depth.is_adaptive(),
            "shortlist": 0,
            "prefill_chunk_tokens": engine::decode::pf_max(),
            "prefill_format": engine::decode::prefill_format().name(),
            "park": opt.park,
            "park_budget_bytes": opt.park_budget,
            "host_cache_budget_bytes": opt.host_cache_budget,
            "resident_host_kv_bytes": resident,
            "idle_unload_s": opt.idle.map(|d| d.as_secs()),
            "round_log": opt.round_log.as_ref().map(|_| true),
            "expert_heat": opt.expert_heat.as_ref().map(|_| true),
            "expert_windows": opt.expert_windows.as_ref().map(|_| true),
            "alias": app.model_id,
            "binary": exe.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy()),
        });
        if flag("--print-config") {
            println!("{}", serde_json::to_string_pretty(&app.config).unwrap());
            return None;
        }
    }
    opt.disk = w.as_ref().and_then(|w| flags.disk(&opt, w));
    opt.disk_requested = opt.disk.is_some();
    if flag("--disk-cache") {
        app.config["disk_cache_enabled"] = serde_json::json!(opt.disk_requested);
    }
    if shutdown.load(Ordering::Acquire) {
        return None;
    }
    #[cfg(feature = "multi-gpu")]
    if let Some(config) = split {
        let w = w
            .as_ref()
            .unwrap_or_else(|| die("--devices needs a loadable q4 model".into()))
            .clone();
        config.probe(&w).unwrap_or_else(|e| die(e));
        let stopped = app.stopped.clone();
        let eog = app.eog.clone();
        let worker = std::thread::Builder::new()
            .name("parallel-engine".into())
            .spawn(move || engine_worker::multi::run(rx, w, config, eog, opt, loaded, stopped))
            .unwrap_or_else(|e| die(format!("cannot start multi-GPU worker: {e}")));
        return Some((addr, Arc::new(app), worker, hud_state, web_port));
    }
    gpu::validate_device().unwrap_or_else(|e| die(e.to_string()));
    let stopped = app.stopped.clone();
    let eog = app.eog.clone();
    opt.turn_start = app.tok.token_id("<think>");
    opt.system_role = match app.tok.encode("system", false)[..] {
        [id] => Some(id),
        _ => None,
    };
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            crate::q35::spawn(config_w, rx, model_path, eog, special, opt, loaded, stopped)
        })
        .unwrap_or_else(|e| die(format!("cannot start engine worker: {e}")));

    Some((addr, Arc::new(app), worker, hud_state, web_port))
}

#[test]
fn cancelled_before_model_lookup() {
    assert!(
        start_interruptible(
            vec!["--model".into(), "missing".into()],
            None,
            Arc::new(AtomicBool::new(true))
        )
        .is_none()
    );
}

#[cfg(feature = "disk-validation")]
mod replay;
#[cfg(feature = "disk-validation")]
pub use replay::replay_plans;
