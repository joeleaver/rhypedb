//! Subscription liveness (GH #71): heartbeat negotiation, the missed-heartbeat
//! deadline, the old-server fallback, and TCP keepalive on every socket. Runs
//! against the wire-faithful mock in `support/sub-server.ts`, with a 100 ms
//! granted interval (a 300 ms deadline) to keep the suite fast.

import { test } from "node:test";
import assert from "node:assert/strict";
import { Socket } from "node:net";

import { AsyncClient, type ClientOptions } from "../src/client.ts";
import { SubscriptionFilter, type Notification } from "../src/subscription.ts";
import { RhypedbError } from "../src/errors.ts";
import { encodeSubscribedPayload } from "../src/subscribe-wire.ts";
import { FrameParser, Req, Resp, encodeErrorPayload, encodeFrame } from "../src/wire.ts";
import { ackSubscribe, eventPayload, spawnSubServer } from "./support/sub-server.ts";

const GRANTED_MS = 100;
const DEADLINE_MS = 3 * GRANTED_MS;

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

test("by default SUBSCRIBE asks for a 30 s heartbeat and the granted interval is exposed", async () => {
  let subscribePayload: Buffer | undefined;
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, {
      ackPayload: encodeSubscribedPayload(GRANTED_MS),
      onSubscribe: (f) => (subscribePayload = f.payload),
    });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    // flags = heartbeat, kinds = all, then [heartbeat_ms = 30 000 BE].
    assert.deepEqual(subscribePayload, Buffer.from([0x04, 0x00, 0x00, 0x00, 0x75, 0x30]));
    assert.equal(sub.heartbeatIntervalMs, GRANTED_MS);
    sub.close();
  } finally {
    client.close();
    server.close();
  }
});

test("subscriptionHeartbeatMs: null subscribes plainly and runs without a deadline", async () => {
  let subscribePayload: Buffer | undefined;
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, { onSubscribe: (f) => (subscribePayload = f.payload) });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port }, { subscriptionHeartbeatMs: null });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    assert.deepEqual(subscribePayload, Buffer.from([0x00, 0x00])); // the pre-heartbeat payload
    assert.equal(sub.heartbeatIntervalMs, undefined);
    // A silent server is not an error without heartbeats.
    const outcome = await Promise.race([sub.next().then(() => "item", () => "error"), sleep(DEADLINE_MS + 150).then(() => "idle")]);
    assert.equal(outcome, "idle");
    sub.close();
  } finally {
    client.close();
    server.close();
  }
});

test("heartbeats are skipped and keep an idle subscription alive past the deadline", async () => {
  let pusher: ReturnType<typeof setInterval> | undefined;
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, {
      ackPayload: encodeSubscribedPayload(GRANTED_MS),
      afterAck: () => {
        // Heartbeats only (req_id 0) for well over two deadlines, then one event.
        pusher = setInterval(() => sub.write(encodeFrame(0, Resp.Heartbeat, Buffer.alloc(0))), GRANTED_MS / 2);
        setTimeout(() => sub.write(encodeFrame(1, Resp.Event, eventPayload("create", "User", 7n, 1n))), 2 * DEADLINE_MS + 100);
      },
    });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    const n = (await sub.next()).value as Notification; // the first item is the event, not a heartbeat
    assert.ok(n.type === "change" && n.change.id === 7n);
    sub.close();
  } finally {
    clearInterval(pusher);
    client.close();
    server.close();
  }
});

test("a silent server ends the subscription with heartbeat_timeout within the deadline", async () => {
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, { ackPayload: encodeSubscribedPayload(GRANTED_MS) }); // then nothing, socket left open
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    const started = performance.now();
    await assert.rejects(sub.next(), (e: unknown) => e instanceof RhypedbError && e.code === "heartbeat_timeout");
    const elapsed = performance.now() - started;
    assert.ok(elapsed >= DEADLINE_MS - 50, `timed out too early: ${elapsed} ms`);
    assert.ok(elapsed < DEADLINE_MS + 1000, `timed out too late: ${elapsed} ms`);
    assert.deepEqual(await sub.next(), { value: undefined, done: true });
    // deliberately NO sub.close(): the timeout tears the socket down (a leak would hang the suite).
  } finally {
    client.close();
    server.close();
  }
});

test("an old server's reserved-flag rejection falls back to a plain SUBSCRIBE on the same connection", async () => {
  const subscribes: Buffer[] = [];
  const { port, server } = await spawnSubServer((sub) => {
    const parser = new FrameParser();
    sub.on("data", (chunk: Buffer) => {
      parser.push(chunk);
      for (let f = parser.next(); f !== null; f = parser.next()) {
        assert.equal(f.kind, Req.Subscribe);
        subscribes.push(f.payload);
        if (subscribes.length === 1) {
          // What an old server's strict filter decoder says about bit 0x04.
          sub.write(encodeFrame(f.reqId, Resp.Error, encodeErrorPayload("subscribe: reserved flag bits set")));
        } else {
          sub.write(encodeFrame(f.reqId, Resp.Subscribed, Buffer.alloc(0)));
          sub.write(encodeFrame(f.reqId, Resp.Event, eventPayload("update", "User", 3n, 2n)));
        }
      }
    });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    assert.equal(subscribes.length, 2);
    assert.equal(subscribes[0]![0]! & 0x04, 0x04); // asked for heartbeats first
    assert.deepEqual(subscribes[1], Buffer.from([0x00, 0x00])); // then plainly
    assert.equal(sub.heartbeatIntervalMs, undefined);
    const n = (await sub.next()).value as Notification;
    assert.ok(n.type === "change" && n.change.id === 3n);
    sub.close();
  } finally {
    client.close();
    server.close();
  }
});

test("heartbeats are skipped while draining for the UNSUBSCRIBE's DONE", async () => {
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, {
      ackPayload: encodeSubscribedPayload(GRANTED_MS),
      onFrame: (f) => {
        if (f.kind !== Req.Unsubscribe) return;
        sub.write(encodeFrame(0, Resp.Heartbeat, Buffer.alloc(0)));
        sub.write(encodeFrame(1, Resp.Event, eventPayload("create", "User", 5n, 1n))); // queued ahead of DONE
        sub.write(encodeFrame(0, Resp.Heartbeat, Buffer.alloc(0)));
        sub.write(encodeFrame(f.reqId, Resp.Done, Buffer.alloc(0)));
      },
    });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    await sub.unsubscribe();
    const n = (await sub.next()).value as Notification;
    assert.ok(n.type === "change" && n.change.id === 5n);
    assert.deepEqual(await sub.next(), { value: undefined, done: true });
  } finally {
    client.close();
    server.close();
  }
});

test("a malformed Subscribed ack fails the open with a decode error", async () => {
  const { port, server } = await spawnSubServer((sub) => {
    ackSubscribe(sub, { ackPayload: Buffer.from([0x00, 0x01]) });
  });
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    await assert.rejects(
      client.subscribe(SubscriptionFilter.all()),
      (e: unknown) => e instanceof RhypedbError && e.code === "decode",
    );
  } finally {
    client.close();
    server.close();
  }
});

test("invalid liveness options are refused before any I/O", async () => {
  const bad: ClientOptions[] = [
    { subscriptionHeartbeatMs: 0 },
    { subscriptionHeartbeatMs: 1.5 },
    { subscriptionHeartbeatMs: 0x1_0000_0000 },
    { keepAliveInitialDelayMs: -1 },
    { keepAliveInitialDelayMs: Number.NaN },
  ];
  for (const opts of bad) {
    await assert.rejects(AsyncClient.connect("127.0.0.1:1", opts), RangeError, JSON.stringify(opts));
  }
});

/** Record `setKeepAlive` calls on every socket while `body` runs. */
async function recordKeepAlive(body: () => Promise<void>): Promise<Array<[boolean | undefined, number | undefined]>> {
  const calls: Array<[boolean | undefined, number | undefined]> = [];
  const original = Socket.prototype.setKeepAlive;
  Socket.prototype.setKeepAlive = function (this: Socket, enable?: boolean, initialDelay?: number) {
    calls.push([enable, initialDelay]);
    return original.call(this, enable, initialDelay);
  };
  try {
    await body();
  } finally {
    Socket.prototype.setKeepAlive = original;
  }
  return calls;
}

/** Connect with `opts`, open one subscription, and close both. */
async function connectAndSubscribe(opts: ClientOptions): Promise<void> {
  const { port, server } = await spawnSubServer((sub) => ackSubscribe(sub));
  const client = await AsyncClient.connect({ host: "127.0.0.1", port }, opts);
  try {
    const sub = await client.subscribe(SubscriptionFilter.all());
    sub.close();
  } finally {
    client.close();
    server.close();
  }
}

test("TCP keepalive is applied to the request connection and every subscription connection", async () => {
  // Default: off (the OS's own setting), as in the Rust client.
  assert.deepEqual(await recordKeepAlive(() => connectAndSubscribe({})), []);
  // Set: one call for the query socket, one for the subscription socket.
  assert.deepEqual(await recordKeepAlive(() => connectAndSubscribe({ keepAliveInitialDelayMs: 5_000 })), [
    [true, 5_000],
    [true, 5_000],
  ]);
  assert.deepEqual(await recordKeepAlive(() => connectAndSubscribe({ keepAliveInitialDelayMs: null })), []);
});
