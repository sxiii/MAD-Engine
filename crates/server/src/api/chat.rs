//! The chat completions endpoint. The SSE stream lives in [`sse`].

mod sse;

use super::*;

mod sink;
use sink::{CancelOnDrop, ChatSink, Msg};

pub(crate) async fn chat(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
    body: Bytes,
) -> Response {
    respond(app, slot, body, false).await
}

pub(super) async fn respond(
    app: Arc<App>,
    slot: Admission,
    body: Bytes,
    anthropic: bool,
) -> Response {
    match chat_inner(app, slot, body, anthropic).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn chat_inner(
    app: Arc<App>,
    slot: Admission,
    body: Bytes,
    anthropic: bool,
) -> Result<Response, ApiError> {
    drop(app.awake()?);
    let req = parse(&body)?;
    // rendering and tokenizing a long conversation takes tens of milliseconds
    let (req, prep, slot) = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || {
            let p = prepare(&app, &req);
            (req, p, slot)
        })
        .await
        .map_err(|e| ApiError::from(Failure::Internal(e.to_string())))?
    };
    let cache_prompt = match req.get("cache_prompt") {
        Some(Value::Bool(v)) => *v,
        None | Some(Value::Null) => true,
        _ => return Err(ApiError::bad("\"cache_prompt\" must be a boolean")),
    };
    let prep = prep?;
    let par = chat_params(&app, &req, &prep)?;
    let Prepared {
        ids,
        sys_end,
        images,
        image_tokens,
        thinking,
        continues,
        tools,
        call_seed,
        spans,
        ..
    } = prep;
    let prompt_len = ids.len();
    let swarm = swarm::advice(&app, &req, prompt_len, cache_prompt && images.is_empty())?;
    let scope = req["metadata"]["session_id"]
        .as_str()
        .zip(req["metadata"]["branch_id"].as_str())
        .filter(|(s, b)| !s.is_empty() && !b.is_empty() && s.len() <= 160 && b.len() <= 80)
        .filter(|_| app.config["h20_side"] == true)
        .map(|pair| json!(pair).to_string());
    let side = if let Some(value) = req.get("h20_side") {
        if scope.is_none()
            || !cache_prompt
            || !images.is_empty()
            || req["native_checkpoint"] == true
            || !matches!(value.as_u64(), Some(2048 | 4096))
            || swarm.is_some()
            || !req["swarm_pair"].is_null()
            || continues
            || call_seed.is_some()
            || (thinking && par.think_budget.is_some())
        {
            return Err(ApiError::bad(
                "unsupported side configuration or missing scope",
            ));
        }
        Some(value.as_u64().unwrap() as usize)
    } else {
        None
    };
    // Send admission headers after enqueue, before Main finishes prefill.
    let acknowledge = par.stream && scope.is_some() && req["h20_admit"] == true && side.is_none();
    if let Some(s) = spans.filter(|_| side.is_none()) {
        s.commit();
    }
    // a streaming answer shows a tool call while it is written (a long `write_file`)
    let tool_id = tools.as_ref().and_then(|_| app.tok.token_id("<tool_call>"));
    // Greedy tool calls must be independent of which conversation ran last.
    // Private text replies inherit tool definitions but must start at their leased fork.
    let match_prefill =
        side.is_none() && tools.is_some() && images.is_empty() && par.sampling.temp <= 0.0;
    let mut text = TextStream::new(thinking, par.stops, tools).incremental(par.stream);
    if continues {
        text = text.continued();
    }
    if let Some(seed) = &call_seed {
        text = text.in_call(seed);
    }

    let id = format!(
        "chatcmpl-{:x}{:04x}",
        now(),
        app.next_id.fetch_add(1, Ordering::Relaxed) & 0xffff
    );
    let (tx, mut rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancel.clone());
    {
        let _admission = app.awake()?;
        let task = app.metrics.requests.fetch_add(1, Ordering::Relaxed) + 1;
        app.metrics.pending.fetch_add(1, Ordering::Relaxed);
        let job = Job {
            req: GenRequest {
                scope: scope.map(|owner| {
                    Box::new(crate::worker::Scope {
                        owner,
                        side,
                        tool_start: side.and(tool_id),
                    })
                }),
                checkpoint: app.config.get("native_checkpoint").is_some()
                    && req["native_checkpoint"] == true,
                swarm_pair: swarm::pair(&req["swarm_pair"]).map(Box::new),
                swarm: swarm.map(Box::new),
                cache_prompt,
                match_prefill,
                prompt: ids,
                sys_end: sys_end.map(|k| k as u32),
                images,
                max_tokens: par.max_tokens,
                sampling: par.sampling,
                seed: par.seed,
                think_budget: par.think_budget.filter(|_| thinking).map(|n| {
                    let end = "</think>";
                    // a model without the token cannot close the block: no budget
                    let end_id = app.tok.token_id(end).unwrap_or(u32::MAX);
                    crate::budget::Budget {
                        n,
                        end_id,
                        tool_id,
                        forced: app.tok.encode(&format!("\n{end}\n\n"), true),
                    }
                }),
            },
            sink: Box::new(ChatSink {
                app: app.clone(),
                task,
                return_progress: par.stream && req["return_progress"] == true,
                text,
                tx,
                _slot: slot.clone(),
                finished: false,
                diagnostic: sink::diagnostic(
                    &app,
                    &id,
                    par.think_budget.filter(|_| thinking),
                    anthropic,
                ),
            }),
            cancel,
            queued: std::time::Instant::now(),
        };
        if app.jobs.send(Command::Gen(job)).is_err() {
            return Err(Failure::Unavailable("the engine thread is gone".into()).into());
        }
    }
    let gone = || ApiError::from(Failure::Internal("the engine thread is gone".into()));
    let created = now();

    // Failures before the first token (load refused, GPU error) get a proper status code — for a
    // streaming request only if they come at once: a client must not wait for the headers while the
    // request sits in the queue or its prompt is decoded.
    let first = if acknowledge {
        None
    } else if par.stream {
        match tokio::time::timeout(app.stream_wait, rx.recv()).await {
            Ok(m) => Some(m.ok_or_else(gone)?),
            Err(_) => None,
        }
    } else {
        Some(rx.recv().await.ok_or_else(gone)?)
    };
    let first = match first {
        Some(Msg::Failed(f)) => return Err(f.into()),
        m => m,
    };

    if !par.stream {
        let first = first.unwrap();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls_out = Vec::new();
        let mut msg = first;
        let (stats, stopped, calls) = loop {
            match msg {
                Msg::Progress(_) => unreachable!("progress is streaming only"),
                Msg::Delta(d) => {
                    reasoning += &d.reasoning;
                    content += &d.content;
                    calls_out.extend(d.tool_calls);
                }
                Msg::Done {
                    stats,
                    stopped,
                    calls,
                } => break (stats, stopped, calls),
                Msg::Failed(f) => return Err(f.into()),
            }
            msg = rx.recv().await.ok_or_else(gone)?;
        };
        drop(guard);
        if par.json {
            content = json_mode::json_only(&content).to_string();
        }
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if !calls_out.is_empty() {
            if message["content"] == "" {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = tool_calls_json(&id, &calls_out);
        }
        return Ok(Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": app.model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(&stats, stopped, calls)}],
            "usage": usage(&stats, image_tokens),
            "timings": timings(&stats),
        }))
        .into_response());
    }

    Ok(sse::response(sse::StreamOut {
        rx,
        first,
        id,
        created,
        prompt_len,
        image_tokens,
        include_usage: par.include_usage,
        head_content: side.is_none(),
        json: par.json,
        whole: app.stream_whole,
        model: app.model_id.clone(),
        guard,
        slot,
    }))
}
