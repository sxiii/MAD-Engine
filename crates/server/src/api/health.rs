//! Worker health and explicit model unloading.

use super::*;

pub(super) async fn health(State(app): State<Arc<App>>) -> (StatusCode, Json<Value>) {
    let stopped = app.stopped.load(Ordering::Acquire);
    let code = if stopped {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (
        code,
        Json(json!({
            "status": if stopped { "stopped" } else { "ok" },
            "loaded": !stopped && app.loaded.load(Ordering::Relaxed),
            "pending": app.metrics.pending.load(Ordering::Relaxed),
        })),
    )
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
    if app.stopped.load(Ordering::Acquire) {
        return Err(Failure::Unavailable("the engine has stopped".into()).into());
    }
    let (done, released) = tokio::sync::oneshot::channel();
    app.jobs
        .send(Command::Unload { done, _slot: slot })
        .map_err(|_| {
            app.stopped.store(true, Ordering::Release);
            Failure::Unavailable("the engine thread is gone".into())
        })?;
    match app.unload_timeout {
        Some(limit) => tokio::time::timeout(limit, released)
            .await
            .map_err(|_| ApiError {
                status: StatusCode::GATEWAY_TIMEOUT,
                kind: "timeout_error",
                msg: "timed out waiting for unload".into(),
            })?,
        None => released.await,
    }
    .map_err(|_| Failure::Unavailable("the engine did not confirm unload".into()))?;
    Ok(Json(json!({"ok": true})))
}
