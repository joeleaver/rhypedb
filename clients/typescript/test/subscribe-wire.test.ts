//! Byte-exact tests of the subscription heartbeat codec (`subscribe-wire.ts`),
//! mirroring `rhypedb_wire::protocol::heartbeat`.

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  FILTER_FLAG_HEARTBEAT,
  HEARTBEAT_MAX_MS,
  HEARTBEAT_MIN_MS,
  HEARTBEAT_MISSES,
  decodeSubscribedPayload,
  encodeSubscribeFilter,
  encodeSubscribedPayload,
  isLegacyHeartbeatRejection,
} from "../src/subscribe-wire.ts";
import { Resp, WireError } from "../src/wire.ts";

test("heartbeat constants match the Rust wire crate", () => {
  assert.equal(Resp.Heartbeat, 0x8c);
  assert.equal(FILTER_FLAG_HEARTBEAT, 0x04);
  assert.equal(HEARTBEAT_MIN_MS, 100);
  assert.equal(HEARTBEAT_MAX_MS, 600_000);
  assert.equal(HEARTBEAT_MISSES, 3);
});

test("subscribe filter with a heartbeat sets bit 0x04 and appends [heartbeat_ms:u32 BE] after kinds", () => {
  assert.deepEqual(
    encodeSubscribeFilter({ kinds: [], heartbeatMs: 30_000 }),
    Buffer.from([0x04, 0x00, 0x00, 0x00, 0x75, 0x30]),
  );
  assert.deepEqual(
    encodeSubscribeFilter({ typeName: "User", objectId: 0x0102030405060708n, kinds: ["update"], heartbeatMs: 0xfffffffe }),
    Buffer.from([
      0x07, // has_type | has_object | heartbeat
      0x00, 0x04, 0x55, 0x73, 0x65, 0x72, // "User"
      0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // object_id
      0x02, // kinds: update
      0xff, 0xff, 0xff, 0xfe, // heartbeat_ms
    ]),
  );
  // No heartbeat → the exact pre-heartbeat payload an old server accepts.
  assert.deepEqual(encodeSubscribeFilter({ kinds: [], heartbeatMs: undefined }), Buffer.from([0x00, 0x00]));
});

test("a heartbeat request outside 1..=2^32-1 or not an integer is refused before encoding", () => {
  for (const bad of [0, -1, 1.5, 0x1_0000_0000, Number.NaN]) {
    assert.throws(() => encodeSubscribeFilter({ kinds: [], heartbeatMs: bad }), WireError, `heartbeatMs ${bad}`);
  }
  assert.deepEqual(encodeSubscribeFilter({ kinds: [], heartbeatMs: 1 }), Buffer.from([0x04, 0x00, 0, 0, 0, 1]));
});

test("the Subscribed ack decodes to the granted interval, or undefined when empty", () => {
  assert.equal(decodeSubscribedPayload(Buffer.alloc(0)), undefined);
  assert.equal(decodeSubscribedPayload(encodeSubscribedPayload()), undefined);
  for (const ms of [1, HEARTBEAT_MIN_MS, 30_000, HEARTBEAT_MAX_MS, 0xffff_ffff]) {
    assert.equal(decodeSubscribedPayload(encodeSubscribedPayload(ms)), ms);
  }
  assert.deepEqual(encodeSubscribedPayload(100), Buffer.from([0, 0, 0, 100]));
});

test("a malformed Subscribed ack is a WireError", () => {
  assert.throws(() => decodeSubscribedPayload(Buffer.from([0, 0, 0, 0])), WireError, "zero interval");
  assert.throws(() => decodeSubscribedPayload(Buffer.from([0, 1])), WireError, "short");
  assert.throws(() => decodeSubscribedPayload(Buffer.from([0, 0, 0, 1, 0])), WireError, "long");
});

test("an old server's reserved-flag rejection is recognised; other errors are not", () => {
  assert.ok(isLegacyHeartbeatRejection("subscribe: reserved flag bits set"));
  assert.ok(!isLegacyHeartbeatRejection("subscriptions not supported"));
  assert.ok(!isLegacyHeartbeatRejection("unknown type `User`"));
});
