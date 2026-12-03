//! Write transactions — the [`Transaction`] builder and the `Transaction`
//! frames, a port of `rhypedb_wire::protocol::txn` and of the Rust client's
//! `txn` module.
//!
//! A transaction is an ordered list of writes that the server commits as one:
//! all of them or none, at one commit version, with one change event per
//! changed object. A create's id is not known until the server runs it, so
//! [`Transaction.create`] gives a handle whose [`placeholder`](CreateOp#placeholder)
//! later operations use wherever an id goes, and that finds the new id in the
//! result:
//!
//! ```ts
//! const tx = new Transaction();
//! const message = tx.create("Message", { subject: "hi" }).placeholder();
//! tx.create("MessageContent", { body: "..." }).setRef("message", message);
//! tx.link("Message", message, "Label", 7n);
//! tx.update("Thread", 9n, { open: true }).onlyIf(".rev == 3");
//! const done = await client.transaction(tx);
//! const id = done.createdId(message);
//! ```
//!
//! If any operation fails (a unique field already taken, an object missing, a
//! guard that does not hold, a security rule that denies it), nothing is
//! applied and the call rejects with the server's error.
//!
//! ```text
//! Transaction request (0x0C)  [flags:u8][origin:u64, if flags & 1][ops: UTF-8 JSON array]
//! Transaction reply   (0x8D)  [version:u64][count:u32] then per operation:
//!     0x01 Created   [id:u64][has_object:u8][object, if has_object]
//!     0x02 Updated   [id:u64][has_object:u8][object, if has_object]
//!     0x03 Deleted
//!     0x04 Linked
//!     0x05 Unlinked  [existed:u8]
//! ```
//!
//! Field values are JSON (strings, numbers, booleans, null; arrays and objects
//! for `Json` fields), coerced to the declared field types as query-language
//! literals are. A `bigint` is sent as an exact JSON integer. An id is a JSON
//! number, a decimal string (every `bigint` id, so ids past 2^53 survive) or
//! `{"ref": name}`. A server that predates the frame answers with its
//! "unknown request type" error, which the client reports as a
//! `transactions_unsupported` error.

import { RhypedbError } from "./errors.ts";
import { checkOrigin } from "./origin.ts";
import { MAX_FRAME_PAYLOAD, Reader, WireError, decodeObjectAt, type DecodedObject } from "./wire.ts";

/** Request flag: an origin follows the flags byte. */
const FLAG_ORIGIN = 0x01;

const TAG_CREATED = 0x01;
const TAG_UPDATED = 0x02;
const TAG_DELETED = 0x03;
const TAG_LINKED = 0x04;
const TAG_UNLINKED = 0x05;

const U64_MAX = (1n << 64n) - 1n;

// ---------------------------------------------------------------------------
// Placeholders and ids
// ---------------------------------------------------------------------------

/**
 * The id a create of a [`Transaction`] will give its object, for later
 * operations of the same transaction to refer to, and to look the id up in the
 * [`TransactionResult`]. Get one from [`CreateOp#placeholder`]. It belongs to
 * the transaction that made it: using it with another transaction throws an
 * `invalid_transaction` error.
 */
export class Placeholder {
  /** The create's position in the transaction. */
  readonly op: number;
  /** The name the create is bound to (its `"as"`). */
  readonly name: string;
  readonly #tx: Transaction;
  /** @internal — created by [`CreateOp#placeholder`]; do not construct directly. */
  constructor(tx: Transaction, op: number, name: string) {
    this.#tx = tx;
    this.op = op;
    this.name = name;
  }
  /** @internal — whether this placeholder was made by `tx`. */
  belongsTo(tx: Transaction): boolean {
    return this.#tx === tx;
  }
}

/** An object id in a transaction operation: a literal id or a [`Placeholder`]. */
export type TxnId = number | bigint | Placeholder;

function invalid(message: string): RhypedbError {
  return new RhypedbError("invalid_transaction", message);
}

function checkName(what: string, value: unknown): string {
  if (typeof value !== "string") throw invalid(`${what} must be a string, got ${typeof value}`);
  return value;
}

/** A placeholder of `tx`'s, or an `invalid_transaction` error. */
function own(tx: Transaction, p: unknown): Placeholder {
  if (!(p instanceof Placeholder)) throw invalid(`expected a Placeholder, got ${typeof p}`);
  if (!p.belongsTo(tx)) throw invalid(`placeholder ${p.name} belongs to a different transaction`);
  return p;
}

/** The JSON text of an id: a number, a decimal string (a `bigint`) or `{"ref": name}`. */
function idJson(tx: Transaction, id: TxnId): string {
  if (typeof id === "number") {
    if (!Number.isSafeInteger(id) || id < 0) {
      throw new RangeError(`object id must be a non-negative safe integer (or a bigint), got ${id}`);
    }
    return String(id);
  }
  if (typeof id === "bigint") {
    if (id < 0n || id > U64_MAX) throw new RangeError(`object id must be in [0, 2^64), got ${id}`);
    return JSON.stringify(id.toString());
  }
  return `{"ref":${JSON.stringify(own(tx, id).name)}}`;
}

// ---------------------------------------------------------------------------
// Field values → JSON text
// ---------------------------------------------------------------------------

/**
 * `value` as JSON text, as `JSON.stringify` writes it (an `undefined` member is
 * left out, `toJSON` is honored) except that a `bigint` is an exact JSON
 * integer rather than an error. A value with no JSON form (a function, a
 * symbol, a non-finite number, a byte array, a `Map`, a cycle) throws.
 */
function jsonText(path: string, value: unknown, key: string, seen: Set<object>): string | undefined {
  switch (typeof value) {
    case "undefined":
      return undefined;
    case "string":
      return JSON.stringify(value);
    case "boolean":
      return value ? "true" : "false";
    case "bigint":
      return value.toString();
    case "number":
      if (!Number.isFinite(value)) throw invalid(`${path} is ${value}, which has no JSON form`);
      return JSON.stringify(value);
    case "function":
    case "symbol":
      throw invalid(`${path} is a ${typeof value}, which has no JSON form`);
  }
  if (value === null) return "null";
  const obj = value as object;
  if (ArrayBuffer.isView(obj) || obj instanceof ArrayBuffer) {
    throw invalid(`${path} is binary data, which has no JSON form; encode it as a string`);
  }
  const toJSON = (obj as { toJSON?: unknown }).toJSON;
  if (typeof toJSON === "function") return jsonText(path, toJSON.call(obj, key), key, seen);
  if (seen.has(obj)) throw invalid(`${path} contains a cycle`);
  seen.add(obj);
  try {
    if (Array.isArray(obj)) {
      const items = obj.map((v, i) => jsonText(`${path}[${i}]`, v, String(i), seen) ?? "null");
      return `[${items.join(",")}]`;
    }
    const proto = Object.getPrototypeOf(obj);
    if (proto !== Object.prototype && proto !== null) {
      throw invalid(`${path} is a ${obj.constructor?.name ?? "non-plain object"}, which has no JSON form`);
    }
    return objectBody(path, obj as Record<string, unknown>, seen);
  } finally {
    seen.delete(obj);
  }
}

/** `{...}` of a plain object's own enumerable members, `undefined` ones left out. */
function objectBody(path: string, obj: Record<string, unknown>, seen: Set<object>): string {
  const members: string[] = [];
  for (const k of Object.keys(obj)) {
    const text = jsonText(`${path}.${k}`, obj[k], k, seen);
    if (text !== undefined) members.push(`${JSON.stringify(k)}:${text}`);
  }
  return `{${members.join(",")}}`;
}

/** The JSON text of an operation's fields: a plain object, encoded now. */
function fieldsJson(what: string, fields: unknown): string {
  if (typeof fields !== "object" || fields === null || Array.isArray(fields)) {
    throw invalid(`${what} must be a plain object, got ${Array.isArray(fields) ? "an array" : String(fields)}`);
  }
  const proto = Object.getPrototypeOf(fields);
  if (proto !== Object.prototype && proto !== null) {
    throw invalid(`${what} must be a plain object, got a ${fields.constructor?.name ?? "non-plain object"}`);
  }
  return objectBody(what, fields as Record<string, unknown>, new Set());
}

// ---------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------

/** One recorded operation, its members already in JSON text form. */
interface OpRecord {
  op: "create" | "update" | "delete" | "link" | "unlink";
  type: string;
  id?: string;
  field?: string;
  targetType?: string;
  target?: string;
  /** `{...}` text; `"{}"` = none. */
  fields?: string;
  /** field → the bound name of an earlier create. */
  refs?: Map<string, string>;
  edgeFields?: string;
  as?: string;
  where?: string;
}

/** An operation's JSON object, members in a fixed order, empty optionals left out. */
function opJson(r: OpRecord): string {
  const m: string[] = [`"op":"${r.op}"`, `"type":${JSON.stringify(r.type)}`];
  if (r.id !== undefined) m.push(`"id":${r.id}`);
  if (r.field !== undefined) m.push(`"field":${JSON.stringify(r.field)}`);
  if (r.targetType !== undefined) m.push(`"target_type":${JSON.stringify(r.targetType)}`);
  if (r.target !== undefined) m.push(`"target":${r.target}`);
  if (r.fields !== undefined && r.fields !== "{}") m.push(`"fields":${r.fields}`);
  if (r.refs !== undefined && r.refs.size > 0) {
    const refs = [...r.refs].map(([f, n]) => `${JSON.stringify(f)}:${JSON.stringify(n)}`);
    m.push(`"refs":{${refs.join(",")}}`);
  }
  if (r.edgeFields !== undefined && r.edgeFields !== "{}") m.push(`"edge_fields":${r.edgeFields}`);
  if (r.as !== undefined) m.push(`"as":${JSON.stringify(r.as)}`);
  if (r.where !== undefined) m.push(`"where":${JSON.stringify(r.where)}`);
  return `{${m.join(",")}}`;
}

/** AND `predicate` onto an operation's guard: `(a) && (b)`. */
function addGuard(r: OpRecord, predicate: string): void {
  const p = checkName("predicate", predicate);
  r.where = r.where === undefined ? p : `(${r.where}) && (${p})`;
}

/**
 * An ordered list of writes, committed atomically by
 * [`AsyncClient#transaction`](./client.ts). Values are encoded when each
 * operation is recorded, so changing an object afterwards does not change the
 * transaction. See the module docs.
 */
export class Transaction {
  readonly #ops: OpRecord[] = [];

  /** The number of operations recorded. */
  get length(): number {
    return this.#ops.length;
  }

  /**
   * Create an object of `typeName` with `fields` (a plain object). Values are
   * coerced to the declared field types as query-language literals are.
   */
  create(typeName: string, fields: Record<string, unknown> = {}): CreateOp {
    const record: OpRecord = {
      op: "create",
      type: checkName("type name", typeName),
      fields: fieldsJson("create fields", fields),
      refs: new Map(),
    };
    this.#ops.push(record);
    return new CreateOp(this, record, this.#ops.length - 1);
  }

  /** Update the object `id` of `typeName` with `fields`. */
  update(typeName: string, id: TxnId, fields: Record<string, unknown> = {}): UpdateOp {
    const record: OpRecord = {
      op: "update",
      type: checkName("type name", typeName),
      id: idJson(this, id),
      fields: fieldsJson("update fields", fields),
      refs: new Map(),
    };
    this.#ops.push(record);
    return new UpdateOp(this, record);
  }

  /** Delete the object `id` of `typeName` (cascading as its schema says). */
  delete(typeName: string, id: TxnId): DeleteOp {
    const record: OpRecord = { op: "delete", type: checkName("type name", typeName), id: idJson(this, id) };
    this.#ops.push(record);
    return new DeleteOp(record);
  }

  /**
   * Link `id` of `typeName` to `target` of `targetType`, through the one
   * relation field between the two types ([`LinkOp#field`] names it when
   * there are several).
   */
  link(typeName: string, id: TxnId, targetType: string, target: TxnId): LinkOp {
    const record = this.#edge("link", typeName, id, targetType, target);
    return new LinkOp(record);
  }

  /**
   * Remove the link from `id` of `typeName` to `target` of `targetType`; the
   * result's `existed` says whether there was one.
   */
  unlink(typeName: string, id: TxnId, targetType: string, target: TxnId): UnlinkOp {
    return new UnlinkOp(this.#edge("unlink", typeName, id, targetType, target));
  }

  /** The wire form of the operations: the JSON array text the request carries. */
  opsJson(): string {
    return `[${this.#ops.map(opJson).join(",")}]`;
  }

  #edge(op: "link" | "unlink", typeName: string, id: TxnId, targetType: string, target: TxnId): OpRecord {
    const record: OpRecord = {
      op,
      type: checkName("type name", typeName),
      id: idJson(this, id),
      targetType: checkName("target type", targetType),
      target: idJson(this, target),
    };
    this.#ops.push(record);
    return record;
  }
}

/** A recorded create: set fields to earlier creates' ids, and get its [`Placeholder`]. */
export class CreateOp {
  readonly #tx: Transaction;
  readonly #record: OpRecord;
  readonly #op: number;
  /** @internal — returned by [`Transaction#create`]. */
  constructor(tx: Transaction, record: OpRecord, op: number) {
    this.#tx = tx;
    this.#record = record;
    this.#op = op;
  }

  /**
   * Set `field` (a link-id field such as `message`) to the id of the object an
   * earlier create of this transaction makes.
   */
  setRef(field: string, p: Placeholder): this {
    this.#record.refs!.set(checkName("field name", field), own(this.#tx, p).name);
    return this;
  }

  /** The placeholder for the object this create makes (binds it as `p<index>`). */
  placeholder(): Placeholder {
    const name = `p${this.#op}`;
    this.#record.as = name;
    return new Placeholder(this.#tx, this.#op, name);
  }
}

/** A recorded update. */
export class UpdateOp {
  readonly #tx: Transaction;
  readonly #record: OpRecord;
  /** @internal — returned by [`Transaction#update`]. */
  constructor(tx: Transaction, record: OpRecord) {
    this.#tx = tx;
    this.#record = record;
  }

  /** Set `field` to the id of the object an earlier create makes. */
  setRef(field: string, p: Placeholder): this {
    this.#record.refs!.set(checkName("field name", field), own(this.#tx, p).name);
    return this;
  }

  /** Abort the transaction unless `predicate` holds on the object (several calls AND). */
  onlyIf(predicate: string): this {
    addGuard(this.#record, predicate);
    return this;
  }
}

/** A recorded delete. */
export class DeleteOp {
  readonly #record: OpRecord;
  /** @internal — returned by [`Transaction#delete`]. */
  constructor(record: OpRecord) {
    this.#record = record;
  }

  /** Abort the transaction unless `predicate` holds on the object (several calls AND). */
  onlyIf(predicate: string): this {
    addGuard(this.#record, predicate);
    return this;
  }
}

/** What a recorded link and a recorded unlink share. */
abstract class EdgeOp {
  protected readonly record: OpRecord;
  /** @internal — returned by [`Transaction#link`] / [`Transaction#unlink`]. */
  constructor(record: OpRecord) {
    this.record = record;
  }

  /** The source's relation field to go through. */
  field(name: string): this {
    this.record.field = checkName("field name", name);
    return this;
  }

  /** Abort the transaction unless `predicate` holds on the source (several calls AND). */
  onlyIf(predicate: string): this {
    addGuard(this.record, predicate);
    return this;
  }
}

/** A recorded unlink. */
export class UnlinkOp extends EdgeOp {}

/** A recorded link. */
export class LinkOp extends EdgeOp {
  /** The edge's own fields (a plain object). */
  edgeFields(fields: Record<string, unknown>): this {
    this.record.edgeFields = fieldsJson("edge fields", fields);
    return this;
  }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/** What one operation of a committed transaction did. */
export type TxnOpResult =
  /** The new object's id, and the object unless the read rules hide it (`null`). */
  | { kind: "created"; id: bigint; object: DecodedObject | null }
  /** The object as the update left it, unless the read rules hide it (`null`). */
  | { kind: "updated"; id: bigint; object: DecodedObject | null }
  | { kind: "deleted" }
  | { kind: "linked" }
  /** `existed`: whether there was an edge to remove. */
  | { kind: "unlinked"; existed: boolean };

/** A committed transaction. */
export class TransactionResult {
  /**
   * The commit version, which every change event of the transaction carries
   * (see [`AsyncClient#headVersion`](./client.ts)).
   */
  readonly version: bigint;
  /** One result per operation, in order. */
  readonly results: readonly TxnOpResult[];
  readonly #tx: Transaction | null;

  /**
   * @internal — `tx` is the transaction the result is for (`null` for a
   * `transaction { ... }` query block, which has no placeholders).
   */
  constructor(version: bigint, results: readonly TxnOpResult[], tx: Transaction | null = null) {
    this.version = version;
    this.results = results;
    this.#tx = tx;
  }

  /** The id the create behind `p` gave its object. */
  createdId(p: Placeholder): bigint | undefined {
    const r = this.#created(p);
    return r?.id;
  }

  /** The object the create behind `p` made, or `undefined` if the read rules hide it. */
  created(p: Placeholder): DecodedObject | undefined {
    return this.#created(p)?.object ?? undefined;
  }

  /** The objects the creates and updates return, in operation order. */
  objects(): DecodedObject[] {
    const out: DecodedObject[] = [];
    for (const r of this.results) {
      if ((r.kind === "created" || r.kind === "updated") && r.object !== null) out.push(r.object);
    }
    return out;
  }

  #created(p: Placeholder): Extract<TxnOpResult, { kind: "created" }> | undefined {
    if (this.#tx === null || !(p instanceof Placeholder) || !p.belongsTo(this.#tx)) {
      throw invalid("placeholder does not belong to the transaction this result is for");
    }
    const r = this.results[p.op];
    return r?.kind === "created" ? r : undefined;
  }
}

// ---------------------------------------------------------------------------
// The frames
// ---------------------------------------------------------------------------

/**
 * Encode a `Transaction` request payload:
 * `[flags:u8][origin:u64, if flags & 1][ops JSON]`.
 */
export function encodeTransactionRequest(tx: Transaction, origin: bigint | null | undefined): Buffer {
  const ops = Buffer.from(tx.opsJson(), "utf8");
  if (origin === null || origin === undefined) return Buffer.concat([Buffer.from([0]), ops]);
  const head = Buffer.allocUnsafe(9);
  head[0] = FLAG_ORIGIN;
  head.writeBigUInt64BE(checkOrigin(origin), 1);
  return Buffer.concat([head, ops]);
}

/**
 * [`encodeTransactionRequest`], refusing (with a `transaction_too_large`
 * error, before any I/O) a payload past the protocol frame cap.
 */
export function transactionRequest(tx: Transaction, origin: bigint | null | undefined): Buffer {
  const payload = encodeTransactionRequest(tx, origin);
  if (payload.length > MAX_FRAME_PAYLOAD) {
    throw new RhypedbError(
      "transaction_too_large",
      `transaction too large: ${tx.length} operations encode to ${payload.length} bytes (frame cap ${MAX_FRAME_PAYLOAD}); split it`,
    );
  }
  return payload;
}

function flag(byte: number): boolean {
  if (byte === 0) return false;
  if (byte === 1) return true;
  throw new WireError(`transaction result: bad flag byte ${byte}`);
}

/**
 * Decode a `Transaction` reply payload. Strict: a truncated payload, an
 * unknown tag, a flag byte other than 0/1 and trailing bytes all throw a
 * `WireError`. `tx` is the transaction it answers (for placeholder lookups).
 */
export function decodeTransactionResult(payload: Buffer, tx: Transaction | null = null): TransactionResult {
  const r = new Reader(payload);
  const version = r.u64("transaction version");
  const count = r.u32("transaction result count");
  const results: TxnOpResult[] = [];
  for (let i = 0; i < count; i++) {
    const tag = r.u8("transaction result tag");
    switch (tag) {
      case TAG_CREATED:
      case TAG_UPDATED: {
        const id = r.u64("transaction result id");
        const object = flag(r.u8("transaction result has_object")) ? decodeObjectAt(r) : null;
        results.push({ kind: tag === TAG_CREATED ? "created" : "updated", id, object });
        break;
      }
      case TAG_DELETED:
        results.push({ kind: "deleted" });
        break;
      case TAG_LINKED:
        results.push({ kind: "linked" });
        break;
      case TAG_UNLINKED:
        results.push({ kind: "unlinked", existed: flag(r.u8("transaction result existed")) });
        break;
      default:
        throw new WireError(`transaction result: unknown tag 0x${tag.toString(16).padStart(2, "0")}`);
    }
  }
  if (!r.atEnd()) throw new WireError("transaction result has trailing bytes");
  return new TransactionResult(version, results, tx);
}

/**
 * Encode a `Transaction` reply payload (for mocks and tests). `objects` are
 * encoded objects (see `encodeObject` in `wire.ts`).
 */
export function encodeTransactionResult(
  version: bigint,
  results: ReadonlyArray<
    | { kind: "created" | "updated"; id: bigint; object: Buffer | null }
    | { kind: "deleted" }
    | { kind: "linked" }
    | { kind: "unlinked"; existed: boolean }
  >,
): Buffer {
  const head = Buffer.allocUnsafe(12);
  head.writeBigUInt64BE(version, 0);
  head.writeUInt32BE(results.length, 8);
  const parts: Buffer[] = [head];
  for (const res of results) {
    switch (res.kind) {
      case "created":
      case "updated": {
        const b = Buffer.allocUnsafe(10);
        b[0] = res.kind === "created" ? TAG_CREATED : TAG_UPDATED;
        b.writeBigUInt64BE(res.id, 1);
        b[9] = res.object === null ? 0 : 1;
        parts.push(b);
        if (res.object !== null) parts.push(res.object);
        break;
      }
      case "deleted":
        parts.push(Buffer.from([TAG_DELETED]));
        break;
      case "linked":
        parts.push(Buffer.from([TAG_LINKED]));
        break;
      case "unlinked":
        parts.push(Buffer.from([TAG_UNLINKED, res.existed ? 1 : 0]));
        break;
    }
  }
  return Buffer.concat(parts);
}

/**
 * Whether an `Error` reply to a `Transaction` request is an old server's
 * "unknown request type" (it predates transactions), not a failed transaction.
 */
export function isLegacyTransactionRejection(message: string): boolean {
  return message.includes("unknown request type") && message.includes("0x0c");
}
