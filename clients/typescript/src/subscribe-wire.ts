//! The subscription frames — a port of `rhypedb_wire::protocol::{subscribe,
//! event, heartbeat}`: the `Subscribe` filter, the `Subscribed` ack, the
//! `Unsubscribe` request, the `Event` JSON envelope, and heartbeat negotiation.
//!
//! ```text
//! Subscribe   (0x06)  [flags:u8] [type_len:u16][type]? [object_id:u64]? [kinds:u8] [heartbeat_ms:u32]?
//! Unsubscribe (0x07)  [sub_req_id:u32]
//! Subscribed  (0x86)  empty, or [granted_ms:u32] when a heartbeat was asked for
//! Event       (0x87)  JSON change-event envelope
//! Heartbeat   (0x8C)  empty, req_id = 0 (connection-level liveness push)
//! ```
//!
//! # Heartbeats (opt-in, so old peers see nothing new)
//!
//! A subscription is silent while nothing matches its filter, so without
//! heartbeats a healthy idle feed looks the same as a half-open connection. The
//! client sets [`FILTER_FLAG_HEARTBEAT`] and appends the interval it asks for;
//! the server clamps it to [`HEARTBEAT_MIN_MS`]..=[`HEARTBEAT_MAX_MS`], acks
//! with the connection's effective interval, then pushes a `Heartbeat` frame
//! every interval while a subscription is live. [`HEARTBEAT_MISSES`] intervals
//! with no bytes received means the connection is dead.
//!
//! A server that predates heartbeats rejects the flag with an `Error` that
//! [`isLegacyHeartbeatRejection`] recognises; nothing was registered, so the
//! client resends a plain `Subscribe` on the same connection.

import { WireError } from "./wire.ts";

/** Format tag stamped into every change-event envelope. */
export const EVENT_FORMAT_TAG = "rhypedb-event-v1";

/** A change-event kind. Matches the lowercase wire form. */
export type ChangeKind = "create" | "update" | "delete";

const KIND_BIT: Record<ChangeKind, number> = { create: 0x01, update: 0x02, delete: 0x04 };
const FILTER_FLAG_TYPE = 0x01;
const FILTER_FLAG_OBJECT = 0x02;
/** Subscribe filter flag: a `[heartbeat_ms:u32]` request follows the kinds byte. */
export const FILTER_FLAG_HEARTBEAT = 0x04;

/** The shortest heartbeat interval a server grants, in milliseconds. */
export const HEARTBEAT_MIN_MS = 100;
/** The longest heartbeat interval a server grants, in milliseconds (10 min). */
export const HEARTBEAT_MAX_MS = 600_000;
/**
 * How many granted intervals may pass with no bytes received before the client
 * declares the subscription connection dead.
 */
export const HEARTBEAT_MISSES = 3;

/**
 * The text an old server's strict filter decoder puts in its `Error` reply when
 * it meets the heartbeat flag. Old servers are frozen, so this is a fixed fact
 * about them; a server that knows the flag never produces it for bit `0x04`.
 */
const LEGACY_REJECTION = "reserved flag bits set";

/** The structural shape `encodeSubscribeFilter` reads (the `SubscriptionFilter`). */
export interface SubscribeFilterParts {
  typeName?: string | undefined;
  objectId?: bigint | undefined;
  kinds: readonly ChangeKind[];
  /**
   * Ask the server for heartbeats at this interval (milliseconds, an integer in
   * `1..=2^32-1`; the server clamps it). Absent = no heartbeat flag, the
   * payload an old server accepts.
   */
  heartbeatMs?: number | undefined;
}

/**
 * Encode a `Subscribe` filter payload: `[flags:u8 bit0=has_type bit1=has_object
 * bit2=heartbeat]` then (if set) `[type_len:u16][type]` and `[object_id:u64]`,
 * then a `[kinds:u8 bitmask]` (bit0 Create / bit1 Update / bit2 Delete; 0 = all
 * kinds), then (if bit2) `[heartbeat_ms:u32]`. An empty type name is treated as
 * "no type filter" (the server rejects a zero-length name), keeping encode
 * round-trippable. Throws `WireError` for a heartbeat outside `1..=2^32-1`.
 */
export function encodeSubscribeFilter(filter: SubscribeFilterParts): Buffer {
  const typeName = filter.typeName && filter.typeName.length > 0 ? filter.typeName : undefined;
  const heartbeatMs = filter.heartbeatMs;
  if (heartbeatMs !== undefined && !isValidHeartbeatRequest(heartbeatMs)) {
    throw new WireError(`subscribe: heartbeat interval ${heartbeatMs} ms is not an integer in 1..=4294967295`);
  }
  const parts: Buffer[] = [];
  let flags = 0;
  if (typeName !== undefined) flags |= FILTER_FLAG_TYPE;
  if (filter.objectId !== undefined) flags |= FILTER_FLAG_OBJECT;
  if (heartbeatMs !== undefined) flags |= FILTER_FLAG_HEARTBEAT;
  parts.push(Buffer.from([flags]));
  if (typeName !== undefined) {
    const b = Buffer.from(typeName, "utf8");
    const lh = Buffer.allocUnsafe(2);
    lh.writeUInt16BE(b.length, 0);
    parts.push(lh, b);
  }
  if (filter.objectId !== undefined) {
    const o = Buffer.allocUnsafe(8);
    o.writeBigUInt64BE(filter.objectId, 0);
    parts.push(o);
  }
  let kinds = 0;
  for (const k of filter.kinds) kinds |= KIND_BIT[k];
  parts.push(Buffer.from([kinds]));
  if (heartbeatMs !== undefined) {
    const h = Buffer.allocUnsafe(4);
    h.writeUInt32BE(heartbeatMs, 0);
    parts.push(h);
  }
  return Buffer.concat(parts);
}

/** Whether `ms` is a heartbeat interval the wire can carry (an integer in `1..=2^32-1`). */
export function isValidHeartbeatRequest(ms: number): boolean {
  return Number.isInteger(ms) && ms >= 1 && ms <= 0xffff_ffff;
}

/**
 * Decode a `Subscribed` ack payload into the granted heartbeat interval in
 * milliseconds. Empty (an old server, or no heartbeat asked for) is
 * `undefined`. Throws `WireError` for any other length or a zero interval.
 */
export function decodeSubscribedPayload(payload: Buffer): number | undefined {
  if (payload.length === 0) return undefined;
  if (payload.length !== 4) {
    throw new WireError(`subscribed: ack payload is ${payload.length} bytes (expected 0 or 4)`);
  }
  const ms = payload.readUInt32BE(0);
  if (ms === 0) throw new WireError("subscribed: granted heartbeat interval is zero");
  return ms;
}

/**
 * Encode a `Subscribed` ack payload (for mocks and tests): `[granted_ms:u32]`
 * when the connection heartbeats, empty otherwise.
 */
export function encodeSubscribedPayload(grantedMs?: number): Buffer {
  if (grantedMs === undefined) return Buffer.alloc(0);
  const out = Buffer.allocUnsafe(4);
  out.writeUInt32BE(grantedMs, 0);
  return out;
}

/**
 * Whether a server's `Error` reply to a heartbeat-flagged `Subscribe` means
 * "this server predates heartbeats" (resend without the flag) rather than a
 * real refusal.
 */
export function isLegacyHeartbeatRejection(errorMessage: string): boolean {
  return errorMessage.includes(LEGACY_REJECTION);
}

/** Encode an `Unsubscribe` request payload: `[sub_req_id:u32]`. */
export function encodeUnsubscribePayload(handle: number): Buffer {
  const out = Buffer.allocUnsafe(4);
  out.writeUInt32BE(handle, 0);
  return out;
}

/**
 * The wire form of a change event (the `RESP_EVENT` JSON). `id`/`version` are
 * decimal strings (lossless past 2^53 through JSON), `type` is the type name,
 * `v` is the format tag, `fields` is best-effort scalars in the `/query` form.
 */
export interface WireEvent {
  v: string;
  kind: string;
  type: string;
  id: string;
  version: string;
  /**
   * The write origin as a decimal string (lossless past 2^53), or absent for an
   * untagged write. An opaque, caller-defined token a subscriber that also writes
   * uses to recognise and skip its own changes.
   */
  origin?: string;
  fields?: Record<string, unknown>;
  /**
   * Present only on a relationship change (a committed link or unlink), an
   * `"update"` carrying the object's `fields` as of that commit. Additive:
   * older clients ignore the key.
   */
  edge?: WireEdge;
}

/** The wire form of a relationship change on the event's object. */
export interface WireEdge {
  op: string;
  /** The relation field on the event's object (forward, or an `@inverse`). */
  field: string;
  /** The type of the object at the other end of the edge. */
  peer_type: string;
  /** The other end's id, as a decimal string (lossless past 2^53). */
  peer_id: string;
}

/** Decode a `RESP_EVENT` payload (JSON). Throws `WireError` if it isn't an object. */
export function decodeEventPayload(payload: Buffer): WireEvent {
  let parsed: unknown;
  try {
    parsed = JSON.parse(payload.toString("utf8"));
  } catch (e) {
    throw new WireError(`event json: ${(e as Error).message}`);
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new WireError("event json: not an object");
  }
  return parsed as WireEvent;
}
