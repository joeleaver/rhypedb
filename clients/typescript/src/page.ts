//! The `Page` reply (`0x8E`): one page of an ordered query and the cursor of
//! the next — a port of `rhypedb_wire::protocol::page`.
//!
//! ```text
//! [cursor_len:u32][cursor utf8]   cursor_len 0 = no next page
//! [count:u32] then count objects  (the Objects payload)
//! ```

import { type DecodedObject, WireError, decodeObjectsPayload, encodeObjectsPayload } from "./wire.ts";

/** Decode a `Page` reply payload. */
export function decodePagePayload(payload: Buffer): { objects: DecodedObject[]; nextCursor: string | null } {
  if (payload.length < 4) throw new WireError("page cursor length missing");
  const len = payload.readUInt32BE(0);
  if (payload.length < 4 + len) throw new WireError("page cursor truncated");
  const cursor = new TextDecoder("utf-8", { fatal: true }).decode(payload.subarray(4, 4 + len));
  const objects = decodeObjectsPayload(payload.subarray(4 + len));
  return { objects, nextCursor: cursor.length > 0 ? cursor : null };
}

/** Encode a `Page` reply payload from encoded objects (for mocks and tests). */
export function encodePagePayload(objects: ReadonlyArray<Buffer>, nextCursor: string | null): Buffer {
  const cursor = Buffer.from(nextCursor ?? "", "utf8");
  const len = Buffer.allocUnsafe(4);
  len.writeUInt32BE(cursor.length, 0);
  return Buffer.concat([len, cursor, encodeObjectsPayload(objects)]);
}
