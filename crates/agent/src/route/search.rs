//! `tool_search`: the way out when the first choice missed. Bounded, and never a loop.
use super::*;

/// One wider host-side pass (TR12) doubles the tool count up to here when the ranking is
/// `unclear`. The same bound `Setup` enforces on `--tool-k`.
const WIDE_K: usize = 64;

impl Router {
    pub(super) fn find(&mut self, scope: &str, a: &Value) -> Result<(Value, Value)> {
        let query = a["query"].as_str().context("missing query")?;
        let limit = a["limit"].as_u64().unwrap_or(5) as usize;
        let start = Instant::now();
        let snap = self.registry.snapshot();
        let mut words = ::routing::text::tokens(query);
        words.sort();
        words.dedup();
        let key = hash(json!([words, limit, snap.hash, self.policy_rev]).to_string());
        // TR11: a refusal that points at handles which do not exist is the dead end the
        // card runs kept. Name the way on for the state the refusals actually find.
        let next = if !self.handed {
            "Use the visible tools or say which capability is missing".to_owned()
        } else {
            let open = self.offers(scope);
            if open.as_object().is_some_and(|m| m.is_empty()) {
                "No handle is open. Use the visible tools or say which capability is missing."
                    .to_owned()
            } else {
                format!(
                    "Call one of these handles with invoke_tool, use the visible tools or say which capability is missing: {open}"
                )
            }
        };
        ensure!(
            !self.searched.contains(&key),
            "same search, same catalog. {next}"
        );
        ensure!(
            self.expansions < EXPANSIONS,
            "search limit for this step. {next}"
        );
        self.searched.insert(key);
        self.expansions += 1;
        let mode = match self.show {
            Show::Ranked(mode) => mode,
            _ => Mode::Bm25,
        };
        let embedded = self.ranker.embeddings();
        let ranking = self.ranker.rank(&snap, &self.access, query, mode);
        let mut found = vec![];
        let mut present = vec![];
        let mut tokens = 0;
        for r in &ranking.tools {
            let Some(e) = snap.get(&r.id).cloned() else {
                continue;
            };
            if found.len() == limit || (r.bm25.is_none() && found.len() >= 3) {
                break;
            }
            if matches!(e.name.as_str(), native::SEARCH | native::INVOKE) && e.native() {
                continue;
            }
            if self.visible.contains_key(&e.alias()) {
                present.push(e.alias());
                continue;
            }
            if self.denied(&e).is_err() {
                continue;
            }
            let cost = e.estimate();
            if tokens + cost > self.limits.budget {
                found.push(json!({"name":e.alias(),"unavailable":
                    format!("schema needs {cost} tokens, {} left", self.limits.budget - tokens)}));
                continue;
            }
            tokens += cost;
            if self.handed {
                let handle = self.handles.issue(&e, self.policy_rev, scope, self.turn);
                found.push(json!({"handle":handle,"name":e.alias(),
                    "description":e.description,"parameters":e.function()["function"]["parameters"]}));
            } else {
                self.chosen.insert(e.id(), e.hash.clone());
                self.found.insert(e.id());
                found.push(json!({"name":e.alias(),"description":e.description}));
            }
        }
        // A matching tool the session may not use is worth a sentence, not a workaround.
        let mut blocked = vec![];
        if found.is_empty() {
            let mut open = self.access.clone();
            for e in snap.entries.values() {
                open.capabilities.extend(e.requires.iter().cloned());
            }
            for r in self
                .ranker
                .rank(&snap, &open, query, Mode::Bm25)
                .tools
                .iter()
                .take(3)
            {
                if let Some(e) = snap.get(&r.id)
                    && let Err(why) = self.denied(e)
                {
                    blocked.push(json!({"name":e.alias(),"reason":why.to_string()}));
                }
            }
        }
        present.truncate(3);
        let note = match (found.is_empty(), self.handed) {
            (true, _) => {
                "No further allowed tool matches. Do not work around a missing permission."
            }
            (_, true) => "Call one with invoke_tool.",
            _ => "These tools can be called from your next message on.",
        };
        let event = json!({"v":1,"turn":self.turn,"query_terms":words.len(),"expansion":self.expansions,
            "found":found.iter().map(|f|&f["name"]).collect::<Vec<_>>(),"used":ranking.used,
            "fallback":ranking.fallback,"schema_tokens":tokens,"cache":self.cache_name(),
            "embeddings":self.ranker.embeddings()-embedded,"router_us":start.elapsed().as_micros() as u64});
        let mut out = json!({"tools":found,"note":note});
        if !present.is_empty() {
            out["already_visible"] = json!(present);
        }
        if !blocked.is_empty() {
            out["not_permitted"] = json!(blocked);
        }
        Ok((out, event))
    }
    /// The `tool_search` description, and with it a line of the tool block (TR12). When the
    /// request shows only a selection of the catalog, it says so and names the sources: a
    /// model that does not know tools are hidden answers that a missing capability does not
    /// exist. Deterministic, like the rest of the block: counts and source names only, never
    /// a score, a revision or a clock.
    pub(super) fn catalog_note(&mut self) -> String {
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
        if matches!(self.resolved, Show::Core | Show::Ranked(_)) {
            let total: usize = count.values().sum();
            return format!(
                "Find a further tool by what it should do. The catalog holds {total} tools ({sources}); not all of them are shown here. Search before you conclude that a tool is missing."
            );
        }
        format!("Find a further tool by what it should do. Sources: {sources}.")
    }

    pub(super) fn ranked(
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
}
