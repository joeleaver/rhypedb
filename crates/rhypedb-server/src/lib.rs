//! The rhypedb server, exposed as a library so it can be embedded by a thin
//! binary (this crate's own `main.rs`) or by another crate that just wants to
//! launch the server (e.g. an app that builds it via a buildpack). The actual
//! entry point is [`run`]; the `#[global_allocator]` lives in the binary crate.

mod admin;
mod config;
mod converters;
mod error_status;
mod exec;
mod head;
mod http;
mod http_conn;
pub mod import;
mod introspection;
mod maintenance;
pub mod protocol;
mod query_cache;
mod restore;
mod serve;
mod startup;
mod state;
mod tcp;
mod txn;
mod write_origin;

// The increment-5 acceptance test: the official sync `rhypedb-client` (+ its
// codegen-generated typed seeds) driven against a REAL in-process server over a
// real socket. In-crate (not in `tests/`) so it can reach the private server
// internals — `AppState`, `handle_connection_stream`, `Vectorizer` — to stand the
// server up; `rhypedb-client`/`rhypedb-codegen` are dev-deps, so this never
// touches the server's runtime dependency set.
#[cfg(test)]
mod client_e2e;

// Tests of the HTTP data plane, the binary protocol, graceful shutdown, schema
// introspection and subscriptions, over an in-process `AppState`.
#[cfg(test)]
mod tests;

pub use startup::run;
pub(crate) use state::AppState;
