//! The chat half of the web dashboard (TODO WD2): `/api/v1/chat/completions` on the dashboard's
//! own listener, the API's chat handler behind the dashboard's state. The permit is taken here the
//! way `crate::api`'s admission middleware takes it, so a dashboard question queues with every
//! other client and reaches the same engine worker; only this one route rides the dashboard's
//! listener, and the page never needs a second origin.

use super::Shared;
use axum::response::IntoResponse;
use std::sync::Arc;

/// The chat route's handler (registered by [`super::router`]).
pub(super) async fn chat(
    axum::extract::State(shared): axum::extract::State<Arc<Shared>>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let Some(app) = shared.api.clone() else {
        return (
            axum::http::StatusCode::NOT_FOUND,
            "this dashboard has no engine attached",
        )
            .into_response();
    };
    let Ok(slot) = shared.slots.clone().try_acquire_owned() else {
        return (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "request queue full",
        )
            .into_response();
    };
    crate::api::chat::chat(
        axum::extract::State(app),
        axum::Extension(Arc::new(slot)),
        body,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::HudState;
    use std::sync::Mutex;

    /// The chat half without an engine answers 404 instead of reaching the GPU.
    #[tokio::test]
    async fn chat_without_engine_is_404() {
        use axum::body::Body;
        use http_body_util::BodyExt;
        use tower::ServiceExt;
        let app = super::super::router(Arc::new(Mutex::new(HudState::default())), None);
        let req = axum::http::Request::post("/api/v1/chat/completions")
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), axum::http::StatusCode::NOT_FOUND);
        let body = res.into_body().collect().await.unwrap().to_bytes();
        assert!(body.starts_with(b"this dashboard has no engine"));
    }
}
