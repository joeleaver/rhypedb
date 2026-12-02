//! The head-version frames — a port of `rhypedb_wire::protocol::head`.
//!
//! The head version is the database's latest committed version: the number
//! every change event carries as `version`. A consumer subscribes, reads the
//! head `h`, then reads state; every commit `<= h` is in those reads, so it
//! skips events whose `version <= h`. Every change the feed reports that
//! commits above `h` arrives as an event (or a lag notice says to re-read).
//! Events from concurrent commits can arrive out of version order, so order
//! by `version` per object, not by arrival.
//!
//! ```text
//! HeadVersion request (0x0B)  empty payload
//! HeadVersion reply   (0x8B)  [version:u64]
//! ```
//!
//! A server that predates the frame answers it with an "unknown request type"
//! error.

import { WireError } from "./wire.ts";

/** Decode a `HeadVersion` reply payload: exactly `[version:u64]`. */
export function decodeHeadVersionPayload(payload: Buffer): bigint {
  if (payload.length !== 8) {
    throw new WireError(`head version reply: expected exactly 8 bytes, got ${payload.length}`);
  }
  return payload.readBigUInt64BE(0);
}

/** Encode a `HeadVersion` reply payload (for mocks and tests). */
export function encodeHeadVersionPayload(version: bigint): Buffer {
  const out = Buffer.allocUnsafe(8);
  out.writeBigUInt64BE(version, 0);
  return out;
}
