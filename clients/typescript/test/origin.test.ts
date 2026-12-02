//! Write-origin frames: the codec (byte layout, matching the Rust
//! `rhypedb_wire::protocol::origin`) and the client methods, against a mock
//! that records every request frame it receives.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:net";

import { AsyncClient } from "../src/client.ts";
import { Query } from "../src/query.ts";
import {
  encodeExecuteWithOriginPayload,
  encodeQueryWithOriginPayload,
  executeRequest,
  queryRequest,
} from "../src/origin.ts";
import {
  FrameParser,
  Req,
  Resp,
  encodeExecutePayload,
  encodeFrame,
  encodeObject,
  encodePreparedPayload,
  encodeQueryPayload,
  type Frame,
} from "../src/wire.ts";

interface User {
  name: string | null;
}

/** 2^53 + 1: lossless only as a bigint. */
const BIG = 9_007_199_254_740_993n;

test("QueryWithOrigin payload: [origin:u64][q_len:u32][utf8]", () => {
  const p = encodeQueryWithOriginPayload(BIG, "User.get(1)");
  assert.equal(p.readBigUInt64BE(0), BIG);
  assert.deepEqual(p.subarray(8), encodeQueryPayload("User.get(1)"));
  // Byte-exact against the Rust codec's layout for a small case.
  assert.deepEqual(
    encodeQueryWithOriginPayload(5n, "T"),
    Buffer.from([0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 1, 0x54]),
  );
});

test("ExecuteWithOrigin payload: [origin:u64][stmt_id:u64]", () => {
  const p = encodeExecuteWithOriginPayload((1n << 64n) - 1n, 42n);
  assert.equal(p.length, 16);
  assert.equal(p.readBigUInt64BE(0), (1n << 64n) - 1n);
  assert.equal(p.readBigUInt64BE(8), 42n);
});

test("no origin sends the plain Query / Execute frame", () => {
  assert.deepEqual(queryRequest("User", null), [Req.Query, encodeQueryPayload("User")]);
  assert.deepEqual(queryRequest("User", undefined), [Req.Query, encodeQueryPayload("User")]);
  assert.deepEqual(executeRequest(3n, null), [Req.Execute, encodeExecutePayload(3n)]);
  assert.equal(queryRequest("User", 0n)[0], Req.QueryWithOrigin);
  assert.equal(executeRequest(3n, 0n)[0], Req.ExecuteWithOrigin);
  assert.equal(Req.QueryWithOrigin, 0x09);
  assert.equal(Req.ExecuteWithOrigin, 0x0a);
});

test("an origin outside u64 is a RangeError", () => {
  assert.throws(() => queryRequest("User", -1n), RangeError);
  assert.throws(() => queryRequest("User", 1n << 64n), RangeError);
  assert.throws(() => executeRequest(1n, 1n << 64n), RangeError);
});

/** A mock that answers every query-bearing frame with one User and records it. */
function startRecorder(): Promise<{ port: number; server: Server; frames: Frame[] }> {
  const frames: Frame[] = [];
  const server = createServer((sock) => {
    const parser = new FrameParser();
    sock.on("data", (chunk: Buffer) => {
      parser.push(chunk);
      for (let f = parser.next(); f !== null; f = parser.next()) {
        frames.push(f);
        const reply =
          f.kind === Req.Prepare
            ? encodeFrame(f.reqId, Resp.Prepared, encodePreparedPayload(7n))
            : encodeFrame(
                f.reqId,
                Resp.Single,
                encodeObject("User", 1n, [["name", { tag: "string", value: "Ann" }]]),
              );
        sock.write(reply);
      }
    });
    sock.on("error", () => {});
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const a = server.address();
      if (a === null || typeof a === "string") throw new Error("no port");
      resolve({ port: a.port, server, frames });
    });
  });
}

test("the *WithOrigin methods send the tagged frames; null sends the plain ones", async () => {
  const { port, server, frames } = await startRecorder();
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  const q = Query.raw<User>('User.create({ name: "Ann" })');
  try {
    assert.equal((await client.createWithOrigin(q, BIG)).data.name, "Ann");
    await client.queryWithOrigin(q.text, 1n);
    assert.equal((await client.fetchWithOrigin(q, 2n)).length, 1);
    await client.executeWithOrigin(q, null);
    const stmt = await client.prepare(q);
    await client.executePreparedWithOrigin(stmt, 3n);
    assert.equal((await client.fetchPreparedWithOrigin(stmt, 4n)).length, 1);
    assert.equal((await client.createPreparedWithOrigin(stmt, undefined)).id, 1n);
    await assert.rejects(client.queryWithOrigin(q.text, -1n), RangeError);

    const seen = frames.map((f) => [f.kind, f.payload]);
    assert.deepEqual(seen, [
      [Req.QueryWithOrigin, encodeQueryWithOriginPayload(BIG, q.text)],
      [Req.QueryWithOrigin, encodeQueryWithOriginPayload(1n, q.text)],
      [Req.QueryWithOrigin, encodeQueryWithOriginPayload(2n, q.text)],
      [Req.Query, encodeQueryPayload(q.text)],
      [Req.Prepare, encodeQueryPayload(q.text)],
      [Req.ExecuteWithOrigin, encodeExecuteWithOriginPayload(3n, 7n)],
      [Req.ExecuteWithOrigin, encodeExecuteWithOriginPayload(4n, 7n)],
      [Req.Execute, encodeExecutePayload(7n)],
    ]);
  } finally {
    client.close();
    server.close();
  }
});
