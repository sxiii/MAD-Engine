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
