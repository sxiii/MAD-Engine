use super::*;
impl Ui {
    pub(super) fn sync(&mut self, chat: &Chat) {
        if self.session != chat.db.session_name() {
            self.drafts
                .insert(self.session.clone(), std::mem::take(&mut self.draft));
            self.session = chat.db.session_name().to_owned();
            self.draft = self.drafts.remove(&self.session).unwrap_or_default();
            self.pos = self.draft.len();
            self.undo.clear();
            self.history.clear();
            self.browsing = None;
            self.recent.clear();
            self.reload(chat);
        } else if self.branch != chat.db.branch {
            self.reload(chat);
        }
        self.private = chat.db.obj.0.parent().unwrap().to_path_buf();
        self.answer = chat
            .s
            .messages
            .iter()
            .rev()
            .find(|m| m["role"] == "assistant" && m["tool_calls"].is_null())
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
            .into();
        self.identity = chat.db.id.clone();
        self.rev = chat.db.head;
        self.branch = chat.db.branch.clone();
        self.context = chat.s.context.clone();
        if self.context["last_completion"].is_object() {
            self.metrics = self.context["last_completion"].clone();
        } else if self.context["occupied"].is_null() {
            self.metrics = Value::Null;
        }
        self.values = Some(control::Values::read(&chat.opts));
        self.config = chat.engine.config.clone();
        self.generated = chat.s.counters.generated;
        self.trust = chat.opts.policy.trust;
        self.can_undo_settings = chat.engine.last.is_some();
        self.role_budget = chat.opts.tokens >= 10 && chat.opts.rounds >= 10;
        self.checks = chat.opts.policy.check.is_some();
        self.edits = chat.opts.policy.edit;
        self.autosave = chat.opts.policy.new_project;
        self.native = chat.backend.is_native();
        self.files = chat.s.tree.keys().cloned().collect();
        self.dirty = true;
    }
    pub fn refresh_history(&mut self, chat: &Chat, line: &str) {
        let gap = self.seq == u64::MAX;
        if gap
            || matches!(
                line.split_whitespace().next(),
                Some("/restore" | "/switch" | "/clear")
            )
        {
            self.reload(chat);
        }
        self.sync(chat);
        // After a gap the completed reply is already in the restored transcript.
        if gap
            && chat
                .s
                .messages
                .last()
                .is_some_and(|m| m["role"] == "assistant")
        {
            self.main_stream = true;
        }
    }
    pub(super) fn reload(&mut self, chat: &Chat) {
        self.pending_review = None;
        self.roles = Value::Null;
        self.metrics = Value::Null;
        self.readback = Value::Null;
        self.decode_history.clear();
        self.tools.clear();
        self.routing = None;
        self.last_mcp_error = None;
        self.close_panel();
        self.log = Log::default();
        self.reset_streams();
        self.restore_messages(chat.s.messages.iter());
    }

    pub fn restore_messages<'a>(&mut self, messages: impl Iterator<Item = &'a Value>) {
        for m in messages {
            if let Some(text) = m["content"].as_str() {
                match m["role"].as_str() {
                    Some("user") => self.log.add(Role::User, text),
                    Some("assistant") => {
                        self.log.delta(Role::Assistant, text);
                        self.log.end(Role::Assistant);
                    }
                    Some("tool") => self
                        .log
                        .add(Role::Tool, m["name"].as_str().unwrap_or("Tool result")),
                    _ => {}
                }
            }
        }
    }

    fn reset_streams(&mut self) {
        self.log.end(Role::Assistant);
        self.log.end(Role::Side);
        self.main_stream = false;
        self.side_stream = false;
    }

    pub fn begin(&mut self, line: &str) {
        self.reset_streams();
        let role = if line.trim_start().starts_with("/btw ") {
            Role::Question
        } else if !chat::command_line(line)
            || matches!(
                line.split_whitespace().next(),
                Some(
                    "/run"
                        | "/plan"
                        | "/review"
                        | "/swarm"
                        | "/swarm2"
                        | "/queue"
                        | "/append"
                        | "/before"
                        | "/steer"
                )
            )
        {
            Role::User
        } else {
            Role::Status
        };
        self.log.add(role, admission::public(line));
        if role.user() {
            self.log.stamp();
        }
    }

    pub(super) fn browse(&mut self, older: bool) {
        let n = self.history.len();
        if n == 0 || (!older && self.browsing.is_none()) {
            return;
        }
        let (index, _, _) = self
            .browsing
            .get_or_insert_with(|| (n, self.draft.clone(), self.pos));
        *index = if older {
            index.saturating_sub(1)
        } else {
            *index + 1
        };
        if let Some(line) = self.history.get(*index) {
            self.replace(line.clone());
        } else if let Some((_, draft, pos)) = self.browsing.take() {
            self.draft = draft;
            self.pos = pos;
        }
    }

    pub(super) fn show_review(&mut self) {
        if self.panel.is_empty()
            && let Some(review) = self.pending_review.take()
        {
            self.panel_result("", &review);
        }
    }

    pub(super) fn finish(&mut self, line: &str, r: Result<Value>) {
        self.running = false;
        self.started = None;
        self.stop = false;
        self.notice = "Ready".into();
        let main = self.main_stream;
        let side = self.side_stream;
        self.reset_streams();
        self.settle_input();
        self.dirty = true;
        if private_command(line) {
            // A server can echo its arguments in both success and failure results.
            match r {
                Ok(data) => self.tool_result("MCP", &data),
                Err(_) => self
                    .log
                    .add(Role::Error, "MCP request failed [arguments hidden]"),
            }
            return;
        }
        match r {
            Ok(data) => {
                for note in data["notes"].as_array().into_iter().flatten() {
                    self.log
                        .add(Role::Status, note.as_str().unwrap_or_default());
                }
                if data.get("confirmed").is_some() {
                    self.readback = data["readback"].clone();
                }
                if data["report"]["workflow"].is_i64() {
                    self.roles["last_review"] = json!({"width":data["report"]["width"],"final":data["report"]["final"],
                    "aggregate_tok_s":data["report"]["aggregate_tok_s"],"wall_ms":data["report"]["wall_ms"]});
                }
                if data["control_review"].is_object() {
                    self.pending_review = Some(data["control_review"].clone());
                    self.show_review();
                }
                if let Some(error) = data["control_review_error"].as_str() {
                    self.log
                        .add(Role::Error, &format!("Settings review failed · {error}"));
                }
                if self.panel_result(line, &data) {
                    self.dirty = true;
                    return;
                }
                if data["save_failed"] == true {
                    self.notice = "Save failed · check /diff".into();
                }
                if let Some(state) = data["live"]["outcome"].as_str() {
                    self.log.add(
                        Role::Status,
                        &format!("Job {} · {state}", data["live"]["job"]),
                    );
                }
                if let Some(a) = data["answer"].as_str() {
                    if !(main || line.starts_with("/btw ") && side) {
                        let role = if line.starts_with("/btw ") {
                            Role::Side
                        } else {
                            Role::Assistant
                        };
                        self.log.delta(role, a);
                        self.log.end(role);
                    }
                    let status = &data["status"];
                    if data["needs_input"] == true {
                        // TR16: a question is not an incomplete turn; mark it as such.
                        self.log.add(
                            Role::Status,
                            "Waiting for your answer · the request asked for input",
                        );
                    } else if let Some(note) = output::incomplete(&data) {
                        self.log.add(Role::Error, &note);
                    } else {
                        self.log.add(
                            if status["result"] == "check failed" || data["save_failed"] == true {
                                Role::Error
                            } else if status["result"] == "check passed" {
                                Role::Done
                            } else {
                                Role::Unverified
                            },
                            &format!(
                                "Turn finished · {}",
                                status["result"].as_str().unwrap_or("side question")
                            ),
                        );
                    }
                } else if let Some(diff) = data["diff"].as_str() {
                    self.log.add(
                        Role::Plain,
                        if diff.is_empty() {
                            "No isolated changes"
                        } else {
                            diff
                        },
                    );
                } else if let Some(confirm) = data["confirmed"].as_str() {
                    self.log.add(
                        Role::Done,
                        &format!("{} · next request {}", confirm, data["next_request"]),
                    );
                } else {
                    self.log.add(
                        Role::Plain,
                        &serde_json::to_string_pretty(&data).unwrap_or_default(),
                    );
                }
            }
            Err(e) => {
                // TR16: a refused MCP call becomes one confirmation, arguments visible.
                if let Some(refused) = e.downcast_ref::<route::Refused>() {
                    self.log.add(
                        Role::Status,
                        &format!(
                            "MCP call refused · {} {} needs approval",
                            refused.server, refused.name
                        ),
                    );
                    self.pending_review = Some(json!({
                        "confirm": format!("/mcp approve {} {} {}", refused.server, refused.name, refused.args),
                    }));
                    self.show_review();
                    self.dirty = true;
                    return;
                }
                if line == "/mcp" || line.trim_start().starts_with("/mcp ") {
                    self.last_mcp_error = Some(clean(&e.to_string()));
                }
                if line.starts_with("/swarm ")
                    || line.starts_with("/swarm2 ")
                    || self.values.as_ref().is_some_and(|v| v.settings.swarm)
                        && !chat::command_line(line)
                {
                    self.roles["error"] = json!(e.to_string());
                }
                if let Some(hint) = output::owners(&e) {
                    self.log.add(Role::Error, &hint);
                }
                self.log.failure(line, &e)
            }
        }
        self.dirty = true;
    }
}
