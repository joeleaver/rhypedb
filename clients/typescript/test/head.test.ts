//! Head-version frames: the codec (byte layout, matching the Rust
//! `rhypedb_wire::protocol::head`) and `AsyncClient.headVersion`, against a
//! mock that records every request frame and answers from a script.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:net";

import { AsyncClient } from "../src/client.ts";
import { RhypedbError } from "../src/errors.ts";
import { decodeHeadVersionPayload, encodeHeadVersionPayload } from "../src/head.ts";
import { FrameParser, Req, Resp, encodeErrorPayload, encodeFrame, type Frame } from "../src/wire.ts";

/** 2^53 + 1: lossless only as a bigint. */
const BIG = 9_007_199_254_740_993n;
const U64_MAX = (1n << 64n) - 1n;

test("HeadVersion reply payload: exactly [version:u64] big-endian", () => {
  for (const v of [0n, 1n, BIG, U64_MAX]) {
    const payload = encodeHeadVersionPayload(v);
    assert.equal(payload.length, 8);
    assert.equal(payload.readBigUInt64BE(0), v);
    assert.equal(decodeHeadVersionPayload(payload), v);
  }
  const full = encodeHeadVersionPayload(7n);
  for (let cut = 0; cut < 8; cut++) {
    assert.throws(() => decodeHeadVersionPayload(full.subarray(0, cut)), /exactly 8 bytes/);
  }
  assert.throws(() => decodeHeadVersionPayload(Buffer.concat([full, Buffer.from([0])])), /exactly 8 bytes/);
});

test("opcodes match the Rust protocol", () => {
  assert.equal(Req.HeadVersion, 0x0b);
  assert.equal(Resp.HeadVersion, 0x8b);
});

/** A mock answering the n-th request frame with `replies[n]`, recording each frame. */
function startScripted(replies: Array<[number, Buffer]>): Promise<{ port: number; server: Server; frames: Frame[] }> {
  const frames: Frame[] = [];
  const server = createServer((sock) => {
    const parser = new FrameParser();
    sock.on("data", (chunk: Buffer) => {
      parser.push(chunk);
      for (let f = parser.next(); f !== null; f = parser.next()) {
        const [kind, payload] = replies[frames.length] ?? [Resp.Error, encodeErrorPayload("no script")];
        frames.push(f);
        sock.write(encodeFrame(f.reqId, kind, payload));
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

test("headVersion sends an empty HeadVersion frame and maps every reply", async () => {
  const { port, server, frames } = await startScripted([
    [Resp.HeadVersion, encodeHeadVersionPayload(BIG)],
    [Resp.Error, encodeErrorPayload("unknown request type 0x0b")],
    [Resp.HeadVersion, Buffer.alloc(7)],
    [Resp.Pong, Buffer.alloc(0)],
    [Resp.HeadVersion, encodeHeadVersionPayload(U64_MAX)],
  ]);
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  const code = (e: unknown) => (e instanceof RhypedbError ? e.code : `not a RhypedbError: ${String(e)}`);
  try {
    assert.equal(await client.headVersion(), BIG);
    await assert.rejects(client.headVersion(), (e) => code(e) === "server");
    await assert.rejects(client.headVersion(), (e) => code(e) === "decode");
    await assert.rejects(client.headVersion(), (e) => code(e) === "unexpected_response");
    // None of those latched the connection: framing stayed intact.
    assert.equal(await client.headVersion(), U64_MAX);

    assert.equal(frames.length, 5);
    for (const f of frames) {
      assert.equal(f.kind, Req.HeadVersion);
      assert.equal(f.payload.length, 0);
    }
  } finally {
    client.close();
    server.close();
  }
});
