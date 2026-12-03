//! Ordered pages through the real clients: `fetch_page` on the sync and
//! async clients against an in-process server, paging a feed with
//! `order_by` + `after` + `limit` until the cursor runs out.

use super::*;
use rhypedb_client::{Direction, Query};
use serde::Deserialize;

const SDL: &str = "type Msg @index(place, at desc) { place: String at: i64 }";

#[derive(Debug, Deserialize)]
struct Msg {
    at: i64,
}

fn seed(state: &AppState) {
    for at in 0..25 {
        for place in ["p", "q"] {
            let fields = [
                ("place".to_string(), Value::String(place.into())),
                ("at".to_string(), Value::I64(at)),
            ];
            state.db().create("Msg", fields.into()).unwrap();
        }
    }
}

fn feed(place: &str) -> Query<Msg> {
    Query::<Msg>::all("Msg")
        .filter(&format!(".place == \"{place}\""))
        .order_by("at", Direction::Desc)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sync_client_pages_a_feed_to_the_end() {
    let state = build_state_for(SDL);
    seed(&state);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let mut seen = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let mut query = feed("p");
            if let Some(cursor) = &after {
                query = query.after(cursor);
            }
            let page = client.fetch_page(&query.limit(10)).unwrap();
            seen.extend(page.rows.iter().map(|row| row.data.at));
            match page.next_cursor {
                Some(cursor) => after = Some(cursor),
                None => break,
            }
        }
        assert_eq!(seen, (0..25).rev().collect::<Vec<_>>());
    })
    .await
    .unwrap();
    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_client_reads_a_page_and_its_cursor() {
    let state = build_state_for(SDL);
    seed(&state);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();
    let first = client.fetch_page(&feed("q").limit(3)).await.unwrap();
    assert_eq!(first.rows.iter().map(|r| r.data.at).collect::<Vec<_>>(), vec![24, 23, 22]);
    let cursor = first.next_cursor.expect("more rows follow");
    let second = client.fetch_page(&feed("q").after(&cursor).limit(3)).await.unwrap();
    assert_eq!(second.rows.iter().map(|r| r.data.at).collect::<Vec<_>>(), vec![21, 20, 19]);
    // A page that reaches the end carries no cursor.
    let last = client.fetch_page(&feed("q").after(&cursor).limit(100)).await.unwrap();
    assert_eq!(last.rows.len(), 22);
    assert!(last.next_cursor.is_none());
    accept_task.abort();
}
