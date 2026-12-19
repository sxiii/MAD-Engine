//! Worker health and explicit model unloading.

use super::*;

pub(super) async fn health(State(app): State<Arc<App>>) -> (StatusCode, Json<Value>) {
    let stopped = app.stopped.load(Ordering::Acquire);
    let code = if stopped {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    let mut body = json!({
        "status": if stopped { "stopped" } else { "ok" },
        "loaded": !stopped && app.loaded.load(Ordering::Acquire),
        "pending": app.metrics.pending.load(Ordering::Relaxed),
    });
    if !stopped && body["loaded"] == false && app.load_refused.load(Ordering::Acquire) {
        body["load_refused"] = json!(true);
    }
    if *app.asleep.lock().unwrap() {
        body["asleep"] = json!(true);
    }
    (code, Json(body))
}

/// MAD-FWSP: hot-reload PLE rows from the `*.plegg` sidecar into the owned
/// table (body: `{"rows": [123, 456, ...]}`). Only answered between runs;
/// 409 when a generation is active, 400 on refusal (no sidecar, busy weights).
pub(super) async fn ple_reload(
    State(app): State<Arc<App>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    if app.stopped.load(Ordering::Acquire) {
        return Err(Failure::Unavailable("the engine has stopped".into()).into());
    }
    let rows: Vec<u64> = body
        .get("rows")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .ok_or_else(|| ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "bad_request",
            msg: "expected {rows: [u64, ...]}".into(),
        })?;
    if rows.is_empty() {
        return Err(ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "bad_request",
            msg: "rows is empty".into(),
        });
    }
    let (done, replied) = tokio::sync::oneshot::channel();
    app.jobs
        .send(Command::ReloadPle { rows, done })
        .map_err(|_| {
            app.stopped.store(true, Ordering::Release);
            Failure::Unavailable("the engine thread is gone".into())
        })?;
    match tokio::time::timeout(std::time::Duration::from_secs(30), replied).await {
        Ok(Ok(Ok(n))) => Ok(Json(json!({"ok": true, "patched": n}))),
        Ok(Ok(Err(e))) => Err(ApiError {
            status: StatusCode::CONFLICT,
            kind: "reload_refused",
            msg: e,
        }),
        Ok(Err(_)) => Err(ApiError {
            status: StatusCode::GATEWAY_TIMEOUT,
            kind: "timeout_error",
            msg: "the engine did not answer the reload".into(),
        }),
        Err(_) => Err(ApiError {
            status: StatusCode::GATEWAY_TIMEOUT,
            kind: "timeout_error",
            msg: "timed out waiting for the reload".into(),
        }),
    }
}

/// Wait for the worker to finish earlier requests and release the model. The next chat reloads it.
pub(super) async fn unload(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
) -> Result<Json<Value>, ApiError> {
    release(app, slot, false).await
}

pub(super) async fn sleep(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
) -> Result<Json<Value>, ApiError> {
    release(app, slot, true).await
}

pub(super) async fn resume(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    if app.stopped.load(Ordering::Acquire) {
        return Err(Failure::Unavailable("the engine has stopped".into()).into());
    }
    *app.asleep.lock().unwrap() = false;
    Ok(Json(json!({"ok":true})))
}

impl App {
    pub(super) fn awake(&self) -> Result<std::sync::MutexGuard<'_, bool>, ApiError> {
        let guard = self.asleep.lock().unwrap();
        if *guard {
            return Err(ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "engine_asleep",
                msg: "engine_asleep: POST /resume to enable inference".into(),
            });
        }
        Ok(guard)
    }
}

async fn release(app: Arc<App>, slot: Admission, sleep: bool) -> Result<Json<Value>, ApiError> {
    if app.stopped.load(Ordering::Acquire) {
        return Err(Failure::Unavailable("the engine has stopped".into()).into());
    }
    let (done, released) = tokio::sync::oneshot::channel();
    {
        let mut gate = app.asleep.lock().unwrap();
        *gate |= sleep;
        app.jobs
            .send(Command::Unload { done, _slot: slot })
            .map_err(|_| {
                app.stopped.store(true, Ordering::Release);
                Failure::Unavailable("the engine thread is gone".into())
            })?;
    }
    // Ordinary unload is cancellable. A sleeping server must still release
    // resources even on HTTP disconnect or timeout. The command owns the permit.
    let wait = async move {
        if sleep {
            tokio::spawn(released).await.is_ok_and(|r| r.is_ok())
        } else {
            released.await.is_ok()
        }
    };
    let limit = app
        .unload_timeout
        .or(sleep.then_some(Duration::from_secs(60)));
    let confirmed = match limit {
        Some(limit) => tokio::time::timeout(limit, wait)
            .await
            .map_err(|_| ApiError {
                status: StatusCode::GATEWAY_TIMEOUT,
                kind: "timeout_error",
                msg: "timed out waiting for unload".into(),
            })?,
        None => wait.await,
    };
    if !confirmed {
        return Err(Failure::Unavailable("the engine did not confirm unload".into()).into());
    }
    Ok(Json(json!({"ok": true})))
}
