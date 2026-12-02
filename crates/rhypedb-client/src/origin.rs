//! Write-origin tagging: the `*_with_origin` verbs of [`Client`] and
//! `AsyncClient`.
//!
//! A write origin is an opaque `u64` of your choosing. The server stamps it on
//! every change event the statement's writes produce — creates, batch creates,
//! updates and deletes, cascaded deletes included (links and unlinks produce
//! no change events) — exactly as the engine's in-process
//! `create_with_origin` / `update_with_origin` / `delete_with_origin` verbs do.
//! A process that both subscribes and writes in reaction to what it sees tags
//! its own writes and subscribes with
//! [`SubscriptionFilter::excluding_origin`](crate::SubscriptionFilter::excluding_origin),
//! so it never reacts to its own changes:
//!
//! ```no_run
//! use rhypedb_client::{Client, Query, SubscriptionFilter};
//! # #[derive(serde::Deserialize)] struct User { name: Option<String> }
//! const ME: u64 = 0x5eed;
//! let client = Client::connect("127.0.0.1:4201")?;
//! let mut feed = client.subscribe(SubscriptionFilter::for_type("User").excluding_origin(ME))?;
//! client.create_with_origin(&Query::<User>::raw(r#"User.create({ name: "Ann" })"#), Some(ME))?;
//! // `feed` never yields the event for Ann: it carries origin ME.
//! # Ok::<(), rhypedb_client::Error>(())
//! ```
//!
//! The origin is a **loop-breaker tag, not an identity**: any client can send
//! any value, so never use it for authorization or auditing.
//!
//! It is chosen **per call**, so one client (one connection) serves tagged and
//! untagged writers alike, and one [`Prepared`] statement can run either way.
//! `None` sends the ordinary `Query` / `Execute` frame, identical to the
//! untagged verbs; `Some` sends `QueryWithOrigin` / `ExecuteWithOrigin`, which a
//! server that predates write origins answers with an
//! "unknown request type" [`Error::Server`](crate::Error::Server).

use serde::de::DeserializeOwned;

use crate::{Client, Prepared, Query, QueryResult, Result, Row};

impl Client {
    /// [`query`](Self::query), stamping `origin` on the change events of every
    /// write the query performs (`None` = untagged).
    pub fn query_with_origin(&self, query: &str, origin: Option<u64>) -> Result<QueryResult> {
        self.run_query(query, origin)
    }

    /// [`fetch`](Self::fetch) with a write origin — for a write that returns
    /// its rows (`T.filter(..).update({..})`).
    pub fn fetch_with_origin<T: DeserializeOwned>(
        &self,
        query: &Query<T>,
        origin: Option<u64>,
    ) -> Result<Vec<Row<T>>> {
        self.run_query(query.as_str(), origin)?.into_typed_rows()
    }

    /// [`create`](Self::create) with a write origin.
    pub fn create_with_origin<T: DeserializeOwned>(
        &self,
        query: &Query<T>,
        origin: Option<u64>,
    ) -> Result<Row<T>> {
        self.run_query(query.as_str(), origin)?.into_typed_single()
    }

    /// [`execute`](Self::execute) with a write origin (`delete`, a write whose
    /// result you don't need, …).
    pub fn execute_with_origin<T>(&self, query: &Query<T>, origin: Option<u64>) -> Result<QueryResult> {
        self.run_query(query.as_str(), origin)
    }

    /// [`execute_prepared`](Self::execute_prepared) with a write origin.
    pub fn execute_prepared_with_origin<T>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<QueryResult> {
        self.run_prepared(stmt, origin)
    }

    /// [`fetch_prepared`](Self::fetch_prepared) with a write origin.
    pub fn fetch_prepared_with_origin<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<Vec<Row<T>>> {
        self.run_prepared(stmt, origin)?.into_typed_rows()
    }

    /// [`create_prepared`](Self::create_prepared) with a write origin.
    pub fn create_prepared_with_origin<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<Row<T>> {
        self.run_prepared(stmt, origin)?.into_typed_single()
    }
}

#[cfg(feature = "async")]
impl crate::AsyncClient {
    /// [`query`](Self::query), stamping `origin` on the change events of every
    /// write the query performs (`None` = untagged). See [`Client::query_with_origin`].
    pub async fn query_with_origin(&self, query: &str, origin: Option<u64>) -> Result<QueryResult> {
        self.run_query(query, origin).await
    }

    /// [`fetch`](Self::fetch) with a write origin.
    pub async fn fetch_with_origin<T: DeserializeOwned>(
        &self,
        query: &Query<T>,
        origin: Option<u64>,
    ) -> Result<Vec<Row<T>>> {
        self.run_query(query.as_str(), origin).await?.into_typed_rows()
    }

    /// [`create`](Self::create) with a write origin.
    pub async fn create_with_origin<T: DeserializeOwned>(
        &self,
        query: &Query<T>,
        origin: Option<u64>,
    ) -> Result<Row<T>> {
        self.run_query(query.as_str(), origin).await?.into_typed_single()
    }

    /// [`execute`](Self::execute) with a write origin.
    pub async fn execute_with_origin<T>(
        &self,
        query: &Query<T>,
        origin: Option<u64>,
    ) -> Result<QueryResult> {
        self.run_query(query.as_str(), origin).await
    }

    /// [`execute_prepared`](Self::execute_prepared) with a write origin.
    pub async fn execute_prepared_with_origin<T>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<QueryResult> {
        self.run_prepared(stmt, origin).await
    }

    /// [`fetch_prepared`](Self::fetch_prepared) with a write origin.
    pub async fn fetch_prepared_with_origin<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<Vec<Row<T>>> {
        self.run_prepared(stmt, origin).await?.into_typed_rows()
    }

    /// [`create_prepared`](Self::create_prepared) with a write origin.
    pub async fn create_prepared_with_origin<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<Row<T>> {
        self.run_prepared(stmt, origin).await?.into_typed_single()
    }
}
