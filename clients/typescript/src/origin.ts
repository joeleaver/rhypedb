//! Write-origin request frames — a port of `rhypedb_wire::protocol::origin`.
//!
//! A write origin is an opaque, caller-chosen u64 the server stamps on every
//! change event a statement's writes produce. A process that also writes in
//! reaction to the change feed tags its writes and subscribes with
//! `SubscriptionFilter.excludingOrigin(...)`, so it never reacts to itself.
//! It is a loop-breaker tag, NOT an identity: never use it for authorization.
//!
//! ```text
//! QueryWithOrigin   (0x09) [origin:u64][q_len:u32][utf8 query]
//! ExecuteWithOrigin (0x0A) [origin:u64][stmt_id:u64]
//! ```
//!
//! With no origin the helpers send the plain `Query` / `Execute` frame, so an
//! untagged request works against a server that predates origins (which
//! answers the new kinds with an "unknown request type" error).

import { Req, encodeExecutePayload, encodeQueryPayload } from "./wire.ts";

/** A write origin: a u64 as a `bigint`, or `null`/`undefined` for untagged. */
export type Origin = bigint | null | undefined;

const U64_MAX = (1n << 64n) - 1n;

/** Throw a `RangeError` unless `origin` is a `bigint` in the u64 range. */
export function checkOrigin(origin: bigint): bigint {
  if (typeof origin !== "bigint" || origin < 0n || origin > U64_MAX) {
    throw new RangeError(`write origin must be a bigint in [0, 2^64), got ${String(origin)}`);
  }
  return origin;
}

/** `[origin:u64][q_len:u32][utf8 query]`. */
export function encodeQueryWithOriginPayload(origin: bigint, query: string): Buffer {
  const head = Buffer.allocUnsafe(8);
  head.writeBigUInt64BE(checkOrigin(origin), 0);
  return Buffer.concat([head, encodeQueryPayload(query)]);
}

/** `[origin:u64][stmt_id:u64]`. */
export function encodeExecuteWithOriginPayload(origin: bigint, stmtId: bigint): Buffer {
  const head = Buffer.allocUnsafe(8);
  head.writeBigUInt64BE(checkOrigin(origin), 0);
  return Buffer.concat([head, encodeExecutePayload(stmtId)]);
}

/** The `[kind, payload]` that runs `query`, tagged with `origin` if there is one. */
export function queryRequest(query: string, origin: Origin): [number, Buffer] {
  return origin === null || origin === undefined
    ? [Req.Query, encodeQueryPayload(query)]
    : [Req.QueryWithOrigin, encodeQueryWithOriginPayload(origin, query)];
}

/** The `[kind, payload]` that runs statement `stmtId`, tagged with `origin` if there is one. */
export function executeRequest(stmtId: bigint, origin: Origin): [number, Buffer] {
  return origin === null || origin === undefined
    ? [Req.Execute, encodeExecutePayload(stmtId)]
    : [Req.ExecuteWithOrigin, encodeExecuteWithOriginPayload(origin, stmtId)];
}
