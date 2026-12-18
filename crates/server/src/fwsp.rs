//! MAD-FWSP (E5): серверная интеграция FWSP — флаги `--fwsp` и эндпоинты
//! `/fwsp/status`, `/fwsp/revert`, `/fwsp/journal/tail`.
//!
//! Сам nudge-ход composing'ится внешним оркестратором (`run-aux-nudge.sh`
//! + CLI `fwsp`); сервер отдаёт состояние, хвост журнала и revert.
//! Kill-switch: `FWSP_AUTO_APPLY=0` понижает режим apply до dry-run
//! (спека ATOMICTUNING.md).

use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::PathBuf;

use fwsp_core::apply;
use fwsp_core::journal::{Journal, Status};
use serde_json::{Value, json};

/// Режим `--fwsp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    DryRun,
    Apply,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "off" => Some(Mode::Off),
            "dry-run" => Some(Mode::DryRun),
            "apply" => Some(Mode::Apply),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::DryRun => "dry-run",
            Mode::Apply => "apply",
        }
    }
}

/// Разобранная и проверенная конфигурация FWSP из командной строки.
#[derive(Clone)]
pub struct Options {
    pub mode: Mode,
    /// `--ngram` — файл `*.plegg` ( FWSP пишет только в него, GGUF pristine ).
    pub plegg: PathBuf,
    /// Журнал записей (по умолчанию рядом с plegg: `<stem>.fwsp.jsonl`).
    pub journal: PathBuf,
    /// `--fwsp-max-rows` — потолок строк на ход (спека: Max_Selected=16).
    pub max_rows: usize,
}

/// Kill-switch активен? `FWSP_AUTO_APPLY=0` — да (дефолт: не задан ⇒ активен).
pub fn kill_switch_active() -> bool {
    std::env::var("FWSP_AUTO_APPLY").is_ok_and(|v| v == "0")
}

impl Options {
    /// Parse and check `--fwsp MODE [--fwsp-journal PATH] [--fwsp-max-rows N]`
    /// together with `--ngram`. Errors are user-facing (`main` turns them into a
    /// clean exit). `None` when `--fwsp` was not passed.
    pub fn from_args(arg: &dyn Fn(&str) -> Option<String>) -> Result<Option<Options>, String> {
        let Some(mode_s) = arg("--fwsp") else {
            return Ok(None);
        };
        let mode = Mode::parse(mode_s.as_str())
            .ok_or_else(|| format!("--fwsp {mode_s}: expected off, dry-run or apply"))?;
        let ngram = arg("--ngram").ok_or_else(|| {
            "--fwsp requires --ngram pointing at a *.plegg sidecar (the GGUF stays pristine)"
                .to_string()
        })?;
        let plegg = PathBuf::from(ngram);
        if plegg.extension().and_then(|e| e.to_str()) != Some("plegg") {
            return Err(format!(
                "--fwsp: {} does not end in .plegg — FWSP writes only to the sidecar mirror",
                plegg.display()
            ));
        }
        // magic-check: the first 8 bytes must be PLEGG001 (fail before serving, not at revert time)
        let mut f = std::fs::File::open(&plegg)
            .map_err(|e| format!("--fwsp: open {}: {e}", plegg.display()))?;
        let mut magic = [0u8; 8];
        use std::io::Read;
        f.read_exact(&mut magic)
            .map_err(|e| format!("--fwsp: read {}: {e}", plegg.display()))?;
        if &magic != b"PLEGG001" {
            return Err(format!(
                "--fwsp: {} is not a plegg file (bad magic)",
                plegg.display()
            ));
        }
        let journal = match arg("--fwsp-journal") {
            Some(p) => PathBuf::from(p),
            None => {
                let stem = plegg.file_stem().and_then(|s| s.to_str()).unwrap_or("fwsp");
                plegg.with_file_name(format!("{stem}.fwsp.jsonl"))
            }
        };
        let max_rows = match arg("--fwsp-max-rows") {
            Some(v) => v
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=64).contains(n))
                .ok_or_else(|| "--fwsp-max-rows: 1..=64".to_string())?,
            None => apply::MAX_SELECTED,
        };
        Ok(Some(Options {
            mode,
            plegg,
            journal,
            max_rows,
        }))
    }

    /// Effective mode after the kill-switch (`FWSP_AUTO_APPLY=0` ⇒ dry-run).
    pub fn effective_mode(&self) -> Mode {
        if self.mode == Mode::Apply && kill_switch_active() {
            Mode::DryRun
        } else {
            self.mode
        }
    }

    /// The apply target for the sidecar (row layout: header + dense 80 B rows).
    fn target(&self) -> Result<apply::Target, String> {
        fwsp_core::inter::plegg_target(&self.plegg)
            .map_err(|e| format!("plegg {}: {e}", self.plegg.display()))
    }

    fn journal(&self) -> Result<Journal, String> {
        Journal::open(&self.journal).map_err(|e| format!("journal {}: {e}", self.journal.display()))
    }

    /// `GET /fwsp/status` — режим, kill-switch, сводка журнала.
    pub fn status(&self) -> Result<Value, String> {
        let journal = self.journal()?;
        let loaded = journal.load().map_err(|e| format!("journal: {e}"))?;
        let mut applied = 0u64;
        let mut pending = 0u64;
        let mut reverted = 0u64;
        let mut last_turn: Option<&str> = None;
        for (rec, st) in loaded.records.values() {
            match st {
                Status::Applied => {
                    applied += 1;
                    last_turn = Some(rec.turn_id.as_str());
                }
                Status::Pending => pending += 1,
                Status::Reverted => reverted += 1,
            }
        }
        Ok(json!({
            "fwsp": true,
            "mode": self.mode.name(),
            "effective_mode": self.effective_mode().name(),
            "kill_switch": kill_switch_active(),
            "plegg": self.plegg.display().to_string(),
            "journal": self.journal.display().to_string(),
            "max_rows": self.max_rows,
            "records": {
                "applied": applied,
                "pending": pending,
                "reverted": reverted,
                "bad_lines": loaded.bad_lines,
            },
            "last_turn": last_turn,
        }))
    }

    /// `GET /fwsp/journal/tail?n=N` — последние N строк журнала как есть.
    pub fn tail(&self, n: usize) -> Result<Value, String> {
        let n = n.clamp(1, 1000);
        let f = match std::fs::File::open(&self.journal) {
            Ok(f) => f,
            // журнала ещё нет (ни одного хода) — пустой хвост, не ошибка
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(json!({ "tail": [], "count": 0 }));
            }
            Err(e) => return Err(format!("journal {}: {e}", self.journal.display())),
        };
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        // последние ~64 KiB хватает на 1000 строк; если нет — читаем весь файл
        let mut reader: Box<dyn BufRead> = if len > 65_536 {
            let mut f2 = f;
            f2.seek(SeekFrom::End(-(65_536i64)))
                .map_err(|e| e.to_string())?;
            Box::new(BufReader::new(f2))
        } else {
            Box::new(BufReader::new(f))
        };
        let mut lines: Vec<String> = Vec::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            lines.push(line.trim_end().to_string());
        }
        // первая (возможно обрезанная) строка — не полная: отбросить, если файл был большой
        if len > 65_536 && !lines.is_empty() {
            lines.remove(0);
        }
        let skip = lines.len().saturating_sub(n);
        Ok(json!({ "tail": &lines[skip..], "count": lines.len().saturating_sub(skip) }))
    }

    /// `POST /fwsp/revert` — откат записей журнала (весь или по turn_id)
    /// через fwsp-core (CORRUPT-refusal встроен). Возвращает id и строки.
    pub fn revert(&self, turn_id: Option<&str>) -> Result<Value, String> {
        let t = self.target()?;
        let journal = self.journal()?;
        let loaded = journal.load().map_err(|e| format!("journal: {e}"))?;
        if loaded.bad_lines > 0 {
            return Err(format!(
                "journal malformed: {} bad lines — refuse (CORRUPT)",
                loaded.bad_lines
            ));
        }
        // строки под откат — для последующего ple-reload
        let rows: Vec<u64> = loaded
            .records
            .iter()
            .filter(|(_, (rec, st))| {
                *st == Status::Applied
                    && rec.file == t.path
                    && turn_id.is_none_or(|t| rec.turn_id == t)
            })
            .map(|(_, (rec, _))| rec.row)
            .collect();
        let reverted = apply::revert(&t, &journal, turn_id).map_err(|e| format!("revert: {e}"))?;
        Ok(json!({
            "ok": true,
            "turn_id": turn_id,
            "reverted": reverted,
            "rows": rows,
        }))
    }
}
