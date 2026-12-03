//! Ordered queries: the `Page` codec (byte layout matching the Rust
//! `rhypedb_wire::protocol::page`), the `orderBy`/`after`/`offset` builders,
//! and `AsyncClient.fetchPage` against a wire-faithful mock that pages a
//! fixed list by cursor.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server, type Socket } from "node:net";

import { AsyncClient } from "../src/client.ts";
import { RhypedbError } from "../src/errors.ts";
import { decodePagePayload, encodePagePayload } from "../src/page.ts";
import { Query } from "../src/query.ts";
import {
  FrameParser,
  Req,
  Resp,
  encodeErrorPayload,
  encodeFrame,
  encodeObject,
  encodeObjectsPayload,
  type Frame,
} from "../src/wire.ts";

interface Msg {
  n: number | null;
}

function msg(id: bigint): Buffer {
  return encodeObject("Msg", id, [["n", { tag: "u32", value: Number(id) }]]);
}

test("Page payload round-trips with and without a cursor, and rejects truncation", () => {
  for (const cursor of ["AQID_-x", null]) {
    const payload = encodePagePayload([msg(1n), msg(2n)], cursor);
    const { objects, nextCursor } = decodePagePayload(payload);
    assert.deepEqual(objects.map((o) => o.id), [1n, 2n]);
    assert.equal(nextCursor, cursor);
  }
  const full = encodePagePayload([msg(1n)], "abc");
  for (const cut of [0, 1, 3, full.length - 1]) {
    assert.throws(() => decodePagePayload(full.subarray(0, cut)));
  }
});

test("orderBy / after / offset compose the query text", () => {
  assert.equal(
    Query.filterOn<Msg>("Msg", '.place == "p"').orderBy("at", "desc").after('a"b').offset(1).limit(20).text,
    'Msg.filter(.place == "p").order_by(.at, desc).after("a\\"b").offset(1).limit(20)',
  );
  assert.equal(Query.all<Msg>("Msg").orderBy("at").text, "Msg.order_by(.at, asc)");
});

/** Five messages, two a page; the cursor is the last id sent. */
function respond(sock: Socket, frame: Frame): void {
  if (frame.kind !== Req.Query) {
    sock.write(encodeFrame(frame.reqId, Resp.Error, encodeErrorPayload("mock: unsupported")));
    return;
  }
  const len = frame.payload.readUInt32BE(0);
  const q = frame.payload.subarray(4, 4 + len).toString("utf8");
  if (!q.includes(".order_by(")) {
    sock.write(encodeFrame(frame.reqId, Resp.Objects, encodeObjectsPayload([msg(1n)])));
    return;
  }
  const after = /\.after\("(\d+)"\)/.exec(q);
  const start = after ? Number(after[1]) + 1 : 1;
  const ids = [start, start + 1].filter((id) => id <= 5);
  const next = ids.length === 2 && ids[1]! < 5 ? String(ids[1]) : null;
  const payload = encodePagePayload(ids.map((id) => msg(BigInt(id))), next);
  sock.write(encodeFrame(frame.reqId, Resp.Page, payload));
}

async function startMock(): Promise<{ port: number; server: Server }> {
  const server = createServer((sock) => {
    const parser = new FrameParser();
    sock.on("data", (chunk: Buffer) => {
      parser.push(chunk);
      for (let f = parser.next(); f !== null; f = parser.next()) respond(sock, f);
    });
    sock.on("error", () => {});
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  if (addr === null || typeof addr === "string") throw new Error("no port");
  return { port: addr.port, server };
}

test("fetchPage follows cursors to the last page", async () => {
  const { port, server } = await startMock();
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });

  const base = Query.all<Msg>("Msg").orderBy("n");
  const seen: bigint[] = [];
  let cursor: string | null = null;
  let pages = 0;
  do {
    const q: Query<Msg> = cursor === null ? base.limit(2) : base.after(cursor).limit(2);
    const page = await client.fetchPage(q);
    seen.push(...page.rows.map((r) => r.id));
    assert.equal(page.rows[0]!.data.n, Number(page.rows[0]!.id));
    cursor = page.nextCursor;
    pages++;
  } while (cursor !== null);
  assert.deepEqual(seen, [1n, 2n, 3n, 4n, 5n]);
  assert.equal(pages, 3);

  // `fetch` flattens a page; the untyped result exposes it.
  assert.deepEqual((await client.fetch(base.limit(2))).map((r) => r.id), [1n, 2n]);
  const raw = await client.query(base.limit(2).text);
  assert.equal(raw.kind, "page");

  // A query that is not ordered is not a page.
  await assert.rejects(client.fetchPage(Query.all<Msg>("Msg")), (e: unknown) => {
    return e instanceof RhypedbError && e.code === "unexpected_shape";
  });

  client.close();
  server.close();
});
