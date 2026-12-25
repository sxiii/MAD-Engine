//! The event view: saved events become the transcript, notices and the tool panel.
use super::*;

impl Ui {
    pub(super) fn receive(&mut self, e: Value) {
        if e["branch"]
            .as_str()
            .is_some_and(|b| b != self.branch && !b.starts_with("role-"))
            || e["revision"] != self.rev
            || e["session"].as_str().is_some_and(|id| id != self.identity)
        {
            return;
        }
        let seq = e["seq"].as_u64().unwrap_or_default();
        if seq <= self.seq {
            return;
        }
        if seq != self.seq + 1 {
            self.notice = "Event gap. Reloading history after turn".into();
            self.seq = u64::MAX;
            return;
        }
        self.seq = seq;
        let d = &e["data"];
        if let Some(role) = e["branch"].as_str().filter(|b| b.starts_with("role-")) {
            self.roles[role]["activity"] = e["event"].clone();
            let lane = &mut self.roles[role];
            if e["event"] == "request" {
                lane["request"] = d.clone();
                lane["task"] = json!(match d["role"].as_str() {
                    Some("P") => "contract and integration",
                    Some("A") => "implementation",
                    Some("B") => "independent regression",
                    Some("C") => "candidate review",
                    _ => "worker",
                });
                self.notice = format!("Generating · {role} · Esc stop");
            }
            if e["event"] == "usage" {
                lane["usage"] = d.clone();
                lane["generated"] = json!(
                    lane["generated"].as_u64().unwrap_or_default()
                        + d["output"].as_u64().unwrap_or_default()
                );
            }
            if e["event"] == "text" {
                let mut value = lane["output"]
                    .take()
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                value.push_str(d.as_str().unwrap_or_default());
                lane["output"] = json!(tail(&value, 16384));
            }
            if e["event"] == "tool_end" {
                lane["last_tool"] = d.clone();
            }
            self.dirty = true;
            return;
        }
        match e["event"].as_str().unwrap_or("") {
            "request" => {
                self.context = d.clone();
                self.main_stream = false;
                self.log.end(Role::Assistant);
                self.notice = format!(
                    "Generating · {} · Esc stop",
                    e["branch"].as_str().unwrap_or("-")
                );
            }
            "live" => self.live_notice(d),
            "side_text" => {
                self.log.delta(Role::Side, d.as_str().unwrap_or(""));
                self.side_stream = true;
            }
            "text" => {
                self.log.delta(Role::Assistant, d.as_str().unwrap_or(""));
                self.main_stream = true;
            }
            "usage" => {
                if let Some(rate) = d["decode"].as_f64().filter(|n| n.is_finite() && *n >= 0.) {
                    self.decode_history.push_back(rate);
                    if self.decode_history.len() > 24 {
                        self.decode_history.pop_front();
                    }
                }
                self.metrics = d.clone();
            }
            "tool_start" => {
                self.notice = format!("Tool {}", d["name"]);
                self.log.add(Role::Tool, &self.notice);
            }
            "tool_end" => self.tool_result(d["name"].as_str().unwrap_or("tool"), &d["output"]),
            // TR16: the routing that picked today's tools, for the tool view.
            "tool_route" => self.routing = Some(d.clone()),
            // TR16: a refused MCP call becomes one confirmation, arguments visible.
            "mcp_refused" => {
                if let (Some(server), Some(name)) = (d["server"].as_str(), d["name"].as_str()) {
                    self.log.add(
                        Role::Status,
                        &format!("MCP call refused · {server} {name} needs approval"),
                    );
                    self.pending_review = Some(json!({
                        "confirm": format!("/mcp approve {server} {name} {}", d["args"]),
                    }));
                    self.show_review();
                }
            }
            _ => {}
        }
        self.dirty = true;
    }
    pub(super) fn tool_result(&mut self, name: &str, output: &Value) {
        self.log
            .add(Role::Tool, &format!("{name} [Ctrl+O details]"));
        self.tools.push(format!(
            "{name}\n{}",
            serde_json::to_string_pretty(output).unwrap_or_default()
        ));
        if self.tools.len() > 32 {
            self.tools.remove(0);
        }
    }
}
