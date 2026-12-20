//! Optional selection of the tools a request shows. Switched off, `Shared` is empty and
//! every request is built exactly as before. A visible tool is a suggestion, not a right:
//! `gate` checks contract, source and permission again before each call.
use super::*;
use ::routing::{
    Access, Entry, Mode, Ranker, Registry, Snapshot,
    catalog::Server,
    handle::Handles,
    select::{Limits, Selection, select},
};
use session::{State, Store};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use tools::Policy;
use wire::Call;

mod gate;
#[cfg(test)]
mod ma09;
mod native;
mod run;
mod search;
mod setup;
mod shared;
mod symbol;
pub use run::run;
pub use setup::{Setup, catalog};
pub use shared::Shared;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Show {
    /// The tools of today, unchanged. Only a shadow candidate is computed.
    Fixed,
    Core,
    All,
    Ranked(Mode),
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cache {
    Static,
    Step,
    Task,
    Handle,
    /// Chosen schemas at the start, handles once the prompt is too large to evaluate again.
    Mixed,
}
/// Automatic expansions until a tool other than the search has run.
const EXPANSIONS: u64 = 2;
/// Below this prompt size a new turn may choose again. The full prefill is then cheap.
const REFRESH: u64 = 8192;
/// One wider host-side pass (TR12) doubles the tool count up to here when the ranking is
/// `unclear`. The same bound `Setup` enforces on `--tool-k`.
const WIDE_K: usize = 64;

pub struct Router {
    show: Show,
    shadow: Option<Mode>,
    cache: Cache,
    limits: Limits,
    registry: Registry,
    ranker: Ranker,
    handles: Handles,
    servers: Vec<Server>,
    sources: BTreeSet<String>,
    /// Chosen at the start of a task and kept, with the contract it was chosen for.
    chosen: BTreeMap<String, String>,
    pinned: BTreeSet<String>,
    fixed: Vec<String>,
    visible: BTreeMap<String, (String, String)>,
    tools: Option<Vec<Value>>,
    access: Access,
    revoked: BTreeSet<String>,
    policy_rev: u64,
    turn: u64,
    expansions: u64,
    searched: BTreeSet<String>,
    /// A search returns handles now instead of changing the tool block.
    handed: bool,
    /// Found by a search in this turn. A new choice per step must not drop them.
    found: BTreeSet<String>,
    executed: HashMap<String, (String, Value)>,
    question: Option<String>,
    /// Compaction, model and binary the current choice belongs to.
    chosen_for: Value,
    marks: BTreeSet<String>,
    /// Settings before the last change, for `engine_restore`.
    pub previous: Option<String>,
}

// The request itself, plus the last visible step of the agent when asked per step.
fn intent(s: &State, step: bool) -> String {
    let text = |role: &str| {
        s.messages
            .iter()
            .rev()
            .find(|m| m["role"] == role)
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
    };
    let cut = |s: &str, n: usize| s[..s.floor_char_boundary(n)].to_owned();
    let mut query = cut(text("user"), 2000);
    if step {
        query.push(' ');
        query.push_str(&cut(text("assistant"), 400));
    }
    query
}

impl Router {
    fn owns(&self, name: &str) -> bool {
        self.show != Show::Fixed
            && self.visible.contains_key(name)
            && !self.fixed.iter().any(|f| f == name)
    }
    fn denied(&self, e: &Entry) -> Result<()> {
        ensure!(
            !self.revoked.contains(&e.id())
                && !self.revoked.contains(&e.namespace)
                && (e.native() || !self.revoked.contains("*")),
            "permission for {} was withdrawn",
            e.alias()
        );
        self.access.check(e)
    }
    /// Bring registry and rights up to date. Returns whether the rights changed.
    fn sync(&mut self, policy: &Policy, s: &State) -> Result<bool> {
        let loaded = |name: &str| policy.loaded.iter().any(|t| t.qualified() == name);
        let base: Vec<Value> = policy
            .schemas_for(s)
            .into_iter()
            .filter(|t| !loaded(t["function"]["name"].as_str().unwrap_or_default()))
            .collect();
        self.fixed = base
            .iter()
            .filter_map(|t| Some(t["function"]["name"].as_str()?.to_owned()))
            .collect();
        let entries = native::entries(&base, policy, &self.catalog_note())?;
        self.registry.replace("native", entries)?;
        let snap = self.registry.snapshot();
        self.pinned = policy
            .loaded
            .iter()
            .filter_map(|t| Some(snap.by_alias(&t.qualified())?.id()))
            .collect();
        let mut access = Access {
            sources: self.sources.clone(),
            ..Default::default()
        };
        for (key, on) in [
            ("edit", policy.edit),
            ("check", policy.check.is_some()),
            ("attachments", !s.attachments.is_empty()),
        ] {
            if on {
                access.capabilities.insert(key.into());
            }
        }
        let changed = access != self.access || self.marks != self.revoked;
        if changed {
            self.access = access;
            self.marks = self.revoked.clone();
            self.policy_rev += 1;
            self.handles.clear();
        }
        Ok(changed)
    }
    /// The `tool_search` description, and with it a line of the tool block (TR12). When the
    /// request shows only a selection of the catalog, it says so and names the sources: a
    /// model that does not know tools are hidden answers that a missing capability does not
    /// exist. Deterministic, like the rest of the block: counts and source names only, never
    /// a score, a revision or a clock.
    fn catalog_note(&mut self) -> String {
        let snap = self.registry.snapshot();
        let mut count = BTreeMap::<&str, usize>::new();
        for e in snap.entries.values().filter(|e| !e.native() && !e.manual) {
            *count.entry(&e.namespace).or_default() += 1;
        }
        let list: Vec<_> = count.iter().map(|(k, n)| format!("{k} ({n})")).collect();
        let sources = list[..list.len().min(24)].join(", ");
        if sources.is_empty() {
            return "Find a further tool by what it should do.".into();
        }
        if matches!(self.show, Show::Core | Show::Ranked(_)) {
            let total: usize = count.values().sum();
            return format!(
                "Find a further tool by what it should do. The catalog holds {total} tools ({sources}); not all of them are shown here. Search before you conclude that a tool is missing."
            );
        }
        format!("Find a further tool by what it should do. Sources: {sources}.")
    }

    fn ranked(
        &mut self,
        snap: &Snapshot,
        query: &str,
        mode: Mode,
        widen: bool,
    ) -> (Selection, Mode, Option<String>, bool) {
        let mut access = self.access.clone();
        // A withdrawn source is gone before ranking. Single tools are filtered below.
        access
            .sources
            .retain(|s| !self.revoked.contains(s) && !self.revoked.contains("*"));
        let mut ranking = self.ranker.rank(snap, &access, query, mode);
        ranking.tools.retain(|r| !self.revoked.contains(&r.id));
        let threshold = (ranking.used == Mode::Adaptive)
            .then(|| self.ranker.head().map(|h| h.threshold))
            .flatten();
        let mut limits = self.limits;
        if let (Some(_), Some(h)) = (threshold, self.ranker.head()) {
            limits.k = limits.k.max(h.max_k);
        }
        let core = native::core(snap, &self.fixed);
        let cost = |id: &str| snap.get(id).map_or(0, |e| e.estimate());
        let mut chosen = select(&ranking, &core, &self.pinned, limits, threshold, cost);
        // TR12: a ranking that cannot decide gets one more host-side pass, twice as wide,
        // inside the same budget. Deterministic, and the event records that it happened.
        // The shadow observer keeps the candidate's own unchanged behaviour.
        let mut widened = false;
        if widen && chosen.unclear && limits.k < WIDE_K {
            let mut wide = limits;
            wide.k = (limits.k * 2).min(WIDE_K);
            let alt = select(&ranking, &core, &self.pinned, wide, threshold, cost);
            if alt.ids.len() > chosen.ids.len() {
                chosen = alt;
                widened = true;
            }
        }
        (chosen, ranking.used, ranking.fallback, widened)
    }

    fn refresh(&mut self, policy: &Policy, s: &State, config: &Value, round: u64) -> Result<Value> {
        let start = Instant::now();
        let embedded = self.ranker.embeddings();
        self.sync(policy, s)?;
        if s.turn != self.turn {
            self.turn = s.turn;
            self.expansions = 0;
            self.searched.clear();
            self.found.clear();
        }
        // Provider call IDs can repeat in the next generation.
        self.executed.clear();
        let snap = self.registry.snapshot();
        let before = self.chosen.clone();
        let mut chosen = std::mem::take(&mut self.chosen);
        chosen.retain(|id, contract| {
            snap.get(id)
                .is_some_and(|e| e.hash == *contract && self.denied(e).is_ok())
        });
        self.chosen = chosen;
        let mut reason = if self.chosen.len() < before.len() {
            "tool withdrawn or changed"
        } else {
            "kept"
        };
        let (mut fallback, mut conflict, mut used) = (None, None, None);
        let mut unclear = false;
        let mut widened = false;
        // The prefix is lost anyway after these, so a new choice costs nothing extra.
        let settled = json!([s.context["last"]["source"], config["fingerprint"]]);
        if self.chosen_for[1] != settled[1] {
            self.chosen.clear();
            self.handles.clear();
            self.found.clear();
            self.searched.clear();
            self.expansions = 0;
        }
        let query = intent(s, self.cache == Cache::Step && round > 0);
        let named = snap.entries.values().any(|e| {
            !e.native()
                && !self.chosen.contains_key(&e.id())
                && ::routing::text::mentions(&query, &e.alias())
        });
        let first = self.chosen_for != settled;
        let small = s.context["input"].as_u64().unwrap_or(0) < REFRESH;
        match self.show {
            Show::Fixed | Show::Core => {}
            Show::All => {
                self.chosen = snap
                    .entries
                    .iter()
                    .filter(|(_, e)| !e.manual && !e.native() && self.denied(e).is_ok())
                    .map(|(id, e)| (id.clone(), e.hash.clone()))
                    .collect();
                reason = "all allowed";
            }
            Show::Ranked(mode) => {
                let again = match self.cache {
                    Cache::Static | Cache::Handle => false,
                    Cache::Step => true,
                    Cache::Task => first || (round == 0 && (small || named)),
                    Cache::Mixed => first || (round == 0 && small),
                };
                if again {
                    let (pick, mode, why, wide) = self.ranked(&snap, &query, mode, true);
                    let stay = self.cache == Cache::Task && !first && !small;
                    let mut keep = self.chosen.clone();
                    keep.retain(|id, _| stay || self.found.contains(id));
                    self.chosen = pick
                        .ids
                        .iter()
                        .filter_map(|id| Some((id.clone(), snap.get(id)?.hash.clone())))
                        .chain(keep)
                        .collect();
                    (used, fallback, conflict, unclear, widened) =
                        (Some(mode), why, pick.conflict, pick.unclear, wide);
                    reason = if first { "start" } else { "new request" };
                }
            }
        }
        self.chosen_for = settled;
        let router_us = start.elapsed().as_micros() as u64;
        self.render(policy, s, &snap);
        let mut event = json!({"v":1,"turn":s.turn,"step":round,"catalog_rev":snap.rev,
            "policy_rev":self.policy_rev,"variant":self.variant(),"cache":self.cache_name(),
            "used":used,"reason":reason,"fallback":fallback,"conflict":conflict,"unclear":unclear,
            "widened":widened,
            "selected":self.chosen.keys().chain(&self.pinned).collect::<BTreeSet<_>>(),
            "visible":self.visible.keys().collect::<Vec<_>>(),
            "selected_count":self.chosen.len(),"visible_count":self.visible.len(),
            "tool_schema_tokens":self.tools.iter().flatten().map(|t|t.to_string().len().div_ceil(4)).sum::<usize>(),
            "tokens_estimated":true,"router_us":router_us,"mode":"active"});
        if let Some(mode) = self.shadow {
            let start = Instant::now();
            let (pick, used, why, _) = self.ranked(&snap, &query, mode, false);
            let space = mode.encoder().then(::routing::vector::blink_space);
            let bundle = self.ranker.head().map(|h| &h.digest);
            let quality = config["fingerprint"].as_str().map(|binding| {
                hash(
                    json!([
                        1,
                        binding,
                        space,
                        bundle,
                        mode,
                        snap.hash,
                        self.access.capabilities,
                        self.access.sources,
                        self.revoked,
                        self.pinned,
                        self.limits.k,
                        self.limits.budget
                    ])
                    .to_string(),
                )
            });
            event["mode"] = json!("shadow");
            event["quality"] = json!({"schema":1,"key":quality,"calibrated":false,
                "encoder_space":space,"bundle":bundle,"binding":config["fingerprint"]});
            if mode.encoder() && self.show == Show::Ranked(Mode::Bm25) {
                event["fallback"] = json!("unverified model and routing combination");
            }
            event["candidate"] = json!({"applied":false,"variant":mode.arm(),"used":used,"fallback":why,
                "selected":pick.ids,"tokens":pick.tokens,"unclear":pick.unclear,
                "router_us":start.elapsed().as_micros() as u64});
        }
        event["embeddings"] = json!(self.ranker.embeddings() - embedded);
        Ok(event)
    }
    /// Would changing the tool block now cost a long prefill?
    fn hand_out(&mut self, s: &State) {
        let large = s.context["input"].as_u64().unwrap_or(0) >= REFRESH;
        self.handed = self.cache == Cache::Handle || (self.cache == Cache::Mixed && large);
    }
    fn variant(&self) -> &'static str {
        match self.show {
            Show::Fixed => "R0",
            Show::Core => "A",
            Show::All => "B",
            Show::Ranked(mode) => mode.arm(),
        }
    }
    fn cache_name(&self) -> &'static str {
        match self.cache {
            _ if matches!(self.show, Show::All | Show::Fixed | Show::Core) => "K0",
            Cache::Static => "K0",
            Cache::Step => "K1",
            Cache::Task => "K2",
            Cache::Handle => "K3",
            Cache::Mixed => "K2+K3",
        }
    }

    /// Core in its usual order, then every other tool by ID. Rank and score never show.
    fn render(&mut self, policy: &Policy, s: &State, snap: &Snapshot) {
        if self.show == Show::Fixed {
            self.tools = Some(policy.schemas_for(s));
            return;
        }
        let handles = matches!(self.cache, Cache::Handle | Cache::Mixed);
        let extra = native::extra(self.show == Show::Core, handles);
        let mut ids: Vec<String> = self
            .fixed
            .iter()
            .map(String::as_str)
            .chain(extra.iter().copied())
            .map(|n| format!("native/{n}"))
            .collect();
        let rest: BTreeSet<_> = self.chosen.keys().chain(&self.pinned).cloned().collect();
        ids.extend(rest);
        self.visible.clear();
        let mut tools = vec![];
        for id in ids {
            let Some(e) = snap.get(&id) else { continue };
            if self.denied(e).is_err() {
                continue;
            }
            self.visible.insert(e.alias(), (id, e.hash.clone()));
            tools.push(e.function());
        }
        self.tools = Some(tools);
    }
}

impl Job<'_> {
    /// `request_user_input` ends the turn as a completed revision. The answer is the next message.
    pub(crate) fn ask(&mut self, question: String) -> Result<Value> {
        self.s.ending = Some("input".into());
        self.db
            .save(self.s, "turn", json!({"ending":"input"}), true)?;
        Ok(json!({"answer":question,"needs_input":true,"status":self.s.status(&self.db.branch)}))
    }
}

#[cfg(test)]
mod tests {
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
                messages: vec![json!({"role":"user","content":"find issues in the tracker"})]
                    .into(),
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
}
