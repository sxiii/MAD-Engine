//! Tests for the router in `route.rs`; the helpers they drive (`catalog_note`, `ranked`) live in search.rs.
use super::*;

fn setup(mode: &str, k: &str, catalog: &Path) -> Setup {
    let mut setup = Setup::default();
    for (key, value) in [
        ("--tool-routing", mode),
        ("--tool-k", k),
        ("--tool-catalog", catalog.to_str().unwrap()),
    ] {
        assert!(setup.option(key, &mut || Ok(value)).unwrap());
    }
    setup
}

fn state() -> State {
    State {
        turn: 1,
        messages: vec![json!({"role":"user","content":"zebra quank, anything else"})].into(),
        ..Default::default()
    }
}

/// Two tools of one source tie on every score, so the ranking is `unclear`. With one
/// tool shown the host makes one wider pass and both fit; with five shown nothing
/// changes. TR12.
#[test]
fn an_unclear_selection_gets_one_wider_host_side_pass() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr12-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = dir.join("catalog.json");
    let tool = |name: &str| {
        json!({"name":name,"description":"A paired tool","effects":["read"],
            "synonyms":["zebra","quank"],"parameters":{"type":"object","properties":{}}})
    };
    fs::write(
        &catalog,
        json!({"version":1,"servers":[{"name":"src","tools":[tool("alpha"),tool("beta")]}]})
            .to_string(),
    )?;
    let policy = Policy::default();
    let event = |k: &str| -> Result<Value> {
        let shared = Shared::open(&setup("rules", k, &catalog), &policy)?;
        let mut r = shared.lock().unwrap();
        r.refresh(&policy, &state(), &json!({}), 0)
    };
    let narrow = event("1")?;
    assert_eq!(narrow["unclear"], json!(true));
    assert_eq!(narrow["widened"], json!(true));
    assert_eq!(narrow["selected_count"], json!(2));
    let wide = event("5")?;
    assert_eq!(wide["unclear"], json!(true));
    assert_eq!(wide["widened"], json!(false));
    assert_eq!(wide["selected_count"], json!(2));
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// The catalog every TR14 test routes over: one tiny source, one tool.
fn tr14_catalog(dir: &Path) -> Result<PathBuf> {
    let catalog = dir.join("catalog.json");
    fs::write(
        &catalog,
        json!({"version":1,"servers":[{"name":"src","tools":[
            {"name":"alpha","description":"A paired tool","effects":["read"],
             "synonyms":["zebra"],"parameters":{"type":"object","properties":{}}}]}]})
        .to_string(),
    )?;
    Ok(catalog)
}

/// TR14: no weights directory at all. The chosen mode says why, once, and the first
/// routing event still carries the fallback.
#[test]
fn tr14_missing_weights_say_why_once() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr14a-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = tr14_catalog(&dir)?;
    let policy = Policy::default();
    let shared = Shared::open(&setup("hybrid", "5", &catalog), &policy)?;
    let note = shared.note().context("no note")?;
    assert!(note.contains("needs the Blink encoder"), "{note}");
    assert!(note.contains("no weights"), "{note}");
    let mut r = shared.lock().unwrap();
    let event = r.refresh(&policy, &state(), &json!({}), 0)?;
    assert_eq!(event["mode"], json!("shadow"));
    assert!(event["candidate"]["fallback"].as_str().is_some(), "{event}");
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// TR14: a weights directory this build cannot read. The message appears once, as one note.
#[test]
fn tr14_unreadable_weights_say_why_once() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr14b-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = tr14_catalog(&dir)?;
    let policy = Policy::default();
    let mut setup = setup("hybrid", "5", &catalog);
    let assets = dir.to_str().unwrap().to_owned();
    assert!(
        setup
            .option("--tool-assets", &mut || Ok(assets.as_str()))
            .unwrap()
    );
    let shared = Shared::open(&setup, &policy)?;
    let note = shared.note().context("no note")?;
    assert!(note.contains("cannot run"), "{note}");
    assert!(note.contains("falling back to BM25"), "{note}");
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// TR14: a damaged bundle — a file of the wrong size — is reported the same single time.
#[test]
fn tr14_damaged_bundle_says_why_once() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr14c-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = tr14_catalog(&dir)?;
    fs::write(dir.join("config.json"), b"not the pinned config")?;
    let policy = Policy::default();
    let mut setup = setup("hybrid", "5", &catalog);
    let assets = dir.to_str().unwrap().to_owned();
    assert!(
        setup
            .option("--tool-assets", &mut || Ok(assets.as_str()))
            .unwrap()
    );
    let shared = Shared::open(&setup, &policy)?;
    let note = shared.note().context("no note")?;
    assert!(note.contains("cannot run"), "{note}");
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// TR14: after `warm`, the first request does not wait for the encoder.
#[test]
fn tr14_the_first_request_after_warm_stays_under_ten_millis() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr14d-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = tr14_catalog(&dir)?;
    let policy = Policy::default();
    let shared = Shared::open(&setup("hybrid", "5", &catalog), &policy)?;
    let mut r = shared.lock().unwrap();
    // The in-memory encoder stands in for the pinned weights, as in ma09.
    r.ranker.encoder(None)?;
    r.ranker.wait = Some(Duration::from_secs(30));
    let snap = r.registry.snapshot();
    match r.ranker.warm(&snap) {
        Ok(()) => {}
        Err(e) => bail!("{e}"),
    }
    let start = Instant::now();
    r.refresh(&policy, &state(), &json!({}), 0)?;
    assert!(
        start.elapsed().as_millis() < 10,
        "first request took {} ms",
        start.elapsed().as_millis()
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// The tool block says tools are hidden only when they are: the selecting modes name
/// the catalog and its sources, the `all` arm keeps the text it was measured with.
#[test]
fn the_tool_block_says_when_tools_are_hidden() -> Result<()> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/tool-routing/catalog.json");
    let catalog: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let servers = catalog["servers"].as_array().context("no servers")?;
    let count = |name: &str| {
        servers
            .iter()
            .find(|s| s["name"] == name)
            .map_or(0, |s| s["tools"].as_array().map_or(0, Vec::len))
    };
    let total: usize = servers
        .iter()
        .map(|s| s["tools"].as_array().map_or(0, Vec::len))
        .sum();
    let policy = Policy::default();
    let description = |mode: &str| -> Result<String> {
        let shared = Shared::open(&setup(mode, "5", &path), &policy)?;
        let mut r = shared.lock().unwrap();
        let s = State {
            turn: 1,
            messages: vec![json!({"role":"user","content":"find issues in the tracker"})].into(),
            ..Default::default()
        };
        r.refresh(&policy, &s, &json!({}), 0)?;
        let tools = r.tools.take().context("no tools")?;
        let f = tools
            .iter()
            .find(|t| t["function"]["name"] == "tool_search")
            .context("tool_search is not shown")?;
        Ok(f["function"]["description"]
            .as_str()
            .context("no description")?
            .to_owned())
    };
    let shown = description("bm25")?;
    assert!(shown.contains(&format!("The catalog holds {total} tools")));
    assert!(shown.contains(&format!("tickets ({})", count("tickets"))));
    assert!(shown.contains("not all of them are shown here"));
    assert!(shown.contains("Search before you conclude that a tool is missing"));
    let all = description("all")?;
    assert!(all.starts_with("Find a further tool by what it should do. Sources: "));
    assert!(!all.contains("conclude"));
    Ok(())
}

/// TR13: auto shows every allowed tool while their schemas fit the token ceiling.
#[test]
fn auto_shows_everything_while_the_schemas_fit() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr13a-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = dir.join("catalog.json");
    let tool = |name: &str| {
        json!({"name":name,"description":"A paired tool","effects":["read"],
            "synonyms":["zebra","quank"],"parameters":{"type":"object","properties":{}}})
    };
    fs::write(
        &catalog,
        json!({"version":1,"servers":[{"name":"src","tools":[
            tool("alpha"),tool("beta"),tool("gamma")]}]})
        .to_string(),
    )?;
    let policy = Policy::default();
    let shared = Shared::open(&setup("auto", "5", &catalog), &policy)?;
    let mut r = shared.lock().unwrap();
    let event = r.refresh(&policy, &state(), &json!({}), 0)?;
    assert_eq!(event["variant"], json!("auto"));
    assert_eq!(event["reason"], json!("all allowed"));
    assert_eq!(event["selected_count"], json!(3));
    assert_eq!(event["cache"], json!("K0"));
    assert_eq!(event["used"], Value::Null);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

/// TR13: past the token ceiling auto falls back to BM25 selection, and the whole
/// catalog is not shown. 600 tools of ~80 schema tokens each sit over AUTO_LIMIT.
#[test]
fn auto_falls_back_to_bm25_past_the_limit() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("mad-tr13b-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let catalog = dir.join("catalog.json");
    let filler = "x".repeat(200);
    let tools: Vec<Value> = (0..600)
        .map(|i| {
            json!({"name":format!("tool_{i:03}"),"description":filler,"effects":["read"],
                "synonyms":["zebra"],"parameters":{"type":"object","properties":{}}})
        })
        .collect();
    fs::write(
        &catalog,
        json!({"version":1,"servers":[{"name":"src","tools":tools}]}).to_string(),
    )?;
    let policy = Policy::default();
    let shared = Shared::open(&setup("auto", "5", &catalog), &policy)?;
    let mut r = shared.lock().unwrap();
    let event = r.refresh(&policy, &state(), &json!({}), 0)?;
    assert_eq!(event["variant"], json!("auto"));
    assert_eq!(event["used"], json!("bm25"));
    assert_eq!(event["cache"], json!("K2"));
    let selected = event["selected_count"].as_u64().context("no count")?;
    // k is 5; every tool ties on the query, so the one wider pass reaches 2 k.
    assert!(selected > 0 && selected <= 10, "selected {selected}");
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
