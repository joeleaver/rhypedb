//! The `Page` reply (`0x8D`): one page of an ordered query and the cursor of
//! the next — a port of `rhypedb_wire::protocol::page`.
//!
//! ```text
//! [cursor_len:u16][cursor utf8]   cursor_len 0 = no next page
//! [count:u32] then count objects  (the Objects payload)
//! ```

import { type DecodedObject, WireError, decodeObjectsPayload, encodeObjectsPayload } from "./wire.ts";

/** Decode a `Page` reply payload. */
export function decodePagePayload(payload: Buffer): { objects: DecodedObject[]; nextCursor: string | null } {
  if (payload.length < 2) throw new WireError("page cursor length missing");
  const len = payload.readUInt16BE(0);
  if (payload.length < 2 + len) throw new WireError("page cursor truncated");
  const cursor = new TextDecoder("utf-8", { fatal: true }).decode(payload.subarray(2, 2 + len));
  const objects = decodeObjectsPayload(payload.subarray(2 + len));
  return { objects, nextCursor: cursor.length > 0 ? cursor : null };
}

/** Encode a `Page` reply payload from encoded objects (for mocks and tests). */
export function encodePagePayload(objects: ReadonlyArray<Buffer>, nextCursor: string | null): Buffer {
  const cursor = Buffer.from(nextCursor ?? "", "utf8");
  const len = Buffer.allocUnsafe(2);
  len.writeUInt16BE(cursor.length, 0);
  return Buffer.concat([len, cursor, encodeObjectsPayload(objects)]);
}
