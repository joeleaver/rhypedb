//! A wire-faithful mock for subscription tests. `AsyncClient.subscribe` opens a
//! SECOND, dedicated connection (separate from the query connection), so the
//! mock accepts two connections: the idle query connection first, then the
//! subscription connection the test's script drives.
//!
//! The real server guarantees RESP_SUBSCRIBED precedes any event, so
//! [`ackSubscribe`] acks first and only then pushes events (via `afterAck`).

import assert from "node:assert/strict";
import { createServer, type Server, type Socket } from "node:net";

import { EVENT_FORMAT_TAG } from "../../src/subscribe-wire.ts";
import { FrameParser, Req, Resp, encodeFrame, type Frame } from "../../src/wire.ts";

/** Spawn a mock accepting the (idle) query conn, then the subscription conn. */
export function spawnSubServer(script: (sub: Socket) => void): Promise<{ port: number; server: Server }> {
  let nthConn = 0;
  const server = createServer((sock) => {
    nthConn += 1;
    sock.on("error", () => {});
    if (nthConn === 1) {
      sock.on("data", () => {}); // the client's request/response connection — idle here
      return;
    }
    script(sock);
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const a = server.address();
      if (a === null || typeof a === "string") throw new Error("no port");
      resolve({ port: a.port, server });
    });
  });
}

/**
 * Ack the SUBSCRIBE, run `afterAck` (push events), route later frames to
 * `onFrame`. `ackPayload` is the `Subscribed` payload (empty by default: no
 * heartbeats granted); `onSubscribe` sees the SUBSCRIBE frame first.
 */
export function ackSubscribe(
  sub: Socket,
  opts: {
    ackPayload?: Buffer;
    onSubscribe?: (f: Frame) => void;
    afterAck?: () => void;
    onFrame?: (f: Frame) => void;
  } = {},
): void {
  const parser = new FrameParser();
  let acked = false;
  sub.on("data", (chunk: Buffer) => {
    parser.push(chunk);
    for (let f = parser.next(); f !== null; f = parser.next()) {
      if (!acked) {
        acked = true;
        assert.equal(f.kind, Req.Subscribe);
        opts.onSubscribe?.(f);
        sub.write(encodeFrame(f.reqId, Resp.Subscribed, opts.ackPayload ?? Buffer.alloc(0)));
        opts.afterAck?.();
      } else {
        opts.onFrame?.(f);
      }
    }
  });
}

/** A well-formed `RESP_EVENT` payload (with a `{ name: "Ada" }` field map unless `withFields` is false). */
export function eventPayload(kind: string, typeName: string, id: bigint, version: bigint, withFields = true): Buffer {
  const we: Record<string, unknown> = {
    v: EVENT_FORMAT_TAG,
    kind,
    type: typeName,
    id: id.toString(),
    version: version.toString(),
  };
  if (withFields) we.fields = { name: "Ada" };
  return Buffer.from(JSON.stringify(we), "utf8");
}
