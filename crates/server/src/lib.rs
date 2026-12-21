//! OpenAI-compatible server for the engine (TODO Phase 8).
//!
//! * [`api`]: the HTTP routes; a chat request becomes a rendered, tokenized prompt and a [`worker::Job`].
//! * [`worker`]: the job a request hands to the GPU thread, and what comes back.
//! * [`engine_worker`]: that thread — lazy load, one or two resident sequences on one session, idle unload.
//! * [`hud`]: the control-center screen for the server's own terminal (TODO U1).
//! * [`tower`]: the vision tower beside the model — image embeddings for the engine thread.
//! * [`text`]: token bytes → reasoning / content deltas, stop strings.
#![recursion_limit = "256"]

#[cfg(not(test))]
#[macro_use(eprintln)]
extern crate stdio;

pub mod api;
mod args;
pub mod body;
pub mod budget;
pub mod engine_worker;
/// MAD-FWSP (E5): server-side FWSP mode + `/fwsp/*` control plane.
pub mod fwsp;
pub mod hud;
mod known_options;
pub mod ngram;
mod profile;
/// qwen35moe serving options (QM4): the flags the minimal q35 worker forces or refuses.
pub mod q35;
pub mod rounds;
pub mod startup;
pub mod text;
pub mod tower;
/// The web stats dashboard (TODO WD1): `--web` serves this on its own port.
pub mod web;
pub mod worker;
